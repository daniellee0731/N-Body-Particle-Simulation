#include "nbody/InitialConditions.h"
#include "nbody/Simulation.h"
#include "nbody/Trajectory.h"
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using D3=std::array<double,3>;
void require(bool x,const char*m){if(!x)throw std::runtime_error(m);}
void compare(nbody::Vec3f a,D3 b,double abs,double rel){double v[]={a.x,a.y,a.z};for(int k=0;k<3;++k)
    require(std::isfinite(v[k])&&std::abs(v[k]-b[k])<=abs+rel*std::abs(b[k]),"GPU/independent FP64 reference mismatch");}
struct Reference{
    std::vector<D3>p,v;std::vector<double>m;
    explicit Reference(const nbody::ParticleState&s){for(auto&q:s){p.push_back({q.position.x,q.position.y,q.position.z});v.push_back({q.velocity.x,q.velocity.y,q.velocity.z});m.push_back(q.mass);}}
    std::vector<D3>forces(double g=1,double eps=.05)const{std::vector<D3>a(p.size());for(std::size_t i=0;i<p.size();++i)for(std::size_t j=0;j<p.size();++j)if(i!=j){double x=p[j][0]-p[i][0],y=p[j][1]-p[i][1],z=p[j][2]-p[i][2];double d=x*x+y*y+z*z+eps*eps;double s=g*m[j]/(d*std::sqrt(d));a[i][0]+=x*s;a[i][1]+=y*s;a[i][2]+=z*s;}return a;}
    void step(double dt=.001,double g=1,double eps=.05){auto a=forces(g,eps);for(std::size_t i=0;i<p.size();++i)for(int k=0;k<3;++k){v[i][k]+=a[i][k]*dt;p[i][k]+=v[i][k]*dt;}}
};
const std::vector<std::string>variants={"orig-naive","orig-tiled","packed-naive","branchless","packed-tiled","reg2","reg4","tile-reg2","tile-reg4","shuffle","soa","fused","bh"};
}
int main(){try{
    // In the Slurm gate, absent GPU is a FAILURE, never a successful skip.
    require(nbody::cudaBackendAvailable(),"GPU integration validation requires a GPU allocation");
    nbody::SimulationConfig c;c.timestep=.001f;
    int passed=0;
    for(int n:{0,1,2,31,33,65,127,257,513,1025})for(int scene=0;scene<2;++scene){
        nbody::ParticleState initial(n);std::mt19937 rng(13579+n);std::uniform_real_distribution<float>d(-1,1);
        for(int i=0;i<n;++i){initial[i].position=scene?nbody::Vec3f{}:nbody::Vec3f{d(rng),d(rng),d(rng)};initial[i].velocity={d(rng)*.01f,d(rng)*.01f,d(rng)*.01f};initial[i].mass=i%7?(.25f+(i%11)*.1f):0;}
        Reference reference(initial);auto forces=reference.forces();for(int k=0;k<3;++k)reference.step();
        for(auto&v:variants)for(int block:{64,128,256,512}){
            auto solver=nbody::makeGpuVariantSolver(v,block,0);auto a=solver->accelerations(initial,c);
            for(int i=0;i<n;++i)compare(a[i],forces[i],2e-4,5e-4);
            auto state=initial;solver->upload(state,c);for(int k=0;k<3;++k)solver->step(state,c);
            // Check state persists through multiple steps without host readback.
            solver->synchronize(state);auto first=state;solver->synchronize(state);
            for(int i=0;i<n;++i){compare(state[i].position,reference.p[i],2e-5,5e-4);compare(state[i].velocity,reference.v[i],2e-4,1e-3);require(state[i].mass==initial[i].mass,"mass or original index changed");require(state[i].position.x==first[i].position.x,"repeat synchronize modified state");}
            // Explicit host reset must replace previously advanced GPU data.
            solver->upload(initial,c);state=initial;solver->step(state,c);solver->synchronize(state);Reference one(initial);one.step();for(int i=0;i<n;++i)compare(state[i].position,one.p[i],2e-5,5e-4);
            ++passed;
        }
    }
    // A configuration change must use current GPU state, not stale host data.
    auto initial=nbody::createInitialState("plummer",65,42,1,.05f);
    for(auto&v:variants){auto solver=nbody::makeGpuVariantSolver(v,64,0);auto state=initial;solver->step(state,c);auto changed=c;changed.timestep=.002f;changed.gravity=.7f;changed.softening=.08f;solver->step(state,changed);solver->synchronize(state);Reference r(initial);r.step();r.step(.002,.7,.08);for(std::size_t i=0;i<state.size();++i)compare(state[i].position,r.p[i],2e-5,5e-4);
        auto unsupported=c;unsupported.integrator=nbody::Integrator::Leapfrog;bool rejected=false;try{solver->step(state,unsupported);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"unsupported GPU integrator accepted");
        auto bad=initial;bad[0].mass=-1;rejected=false;try{solver->upload(bad,c);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"negative mass accepted");}
    // Production Simulation -> CPU readback -> .nbody -> existing reader.
    const auto temp=std::filesystem::temp_directory_path()/("nbody-gpu-integration-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".nbody");
    for(auto b:{nbody::Backend::CudaNaive,nbody::Backend::CudaTiled,nbody::Backend::CudaPackedNaive,nbody::Backend::CudaPackedTiled,nbody::Backend::CudaFused,nbody::Backend::CudaBarnesHut}){
        nbody::Simulation sim(initial,c,nbody::makeCudaSolver(b,64,.5f));
        {nbody::TrajectoryMetadata m;m.particleCount=initial.size();m.timestep=c.timestep;m.preset="plummer";m.backend=nbody::backendName(b);m.integrator="semi-implicit-euler";
         nbody::TrajectoryWriter writer(temp.string(),m);
         for(int step=0;step<3;++step){if(step)sim.step();std::vector<nbody::scientific::Particle> frame;for(auto&q:sim.particles())frame.push_back({{q.position.x,q.position.y,q.position.z},{q.velocity.x,q.velocity.y,q.velocity.z},q.mass});writer.append(frame,step);}writer.finish();}
        {nbody::TrajectoryReader reader(temp.string());require(reader.metadata().frameCount==3&&reader.metadata().particleCount==65,"recording metadata mismatch");auto last=reader.readFrame(2);for(std::size_t i=0;i<last.size();++i)require(last[i].x==sim.particles()[i].position.x,"recorded frame differs from GPU readback");}
        std::filesystem::remove(temp);
    }
    std::cout<<"PASS "<<passed<<" FP64 force/step/reset cases + config changes + production recording roundtrip\n";
}catch(const std::exception&e){std::cerr<<"GPU INTEGRATION FAIL: "<<e.what()<<'\n';return 1;}}
