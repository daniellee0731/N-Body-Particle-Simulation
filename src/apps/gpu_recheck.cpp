#include "nbody/GpuBenchmarkProtocol.h"
#include "nbody/InitialConditions.h"
#include "nbody/Solver.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
using D3=std::array<double,3>;
struct Case {std::string variant;int block=256;float theta=0;std::string label;};
struct Options {
    std::string mode="bench",scenario="plummer",output="recheck.csv";
    std::vector<int> counts{8192};
    std::vector<Case> cases;
    int reps=10,k=4,samples=256;
    double minMs=1000,warmMs=500;
    unsigned orderSeed=20261124;
    nbody::SimulationConfig physics;
    Options(){physics.timestep=.001f;}
};
std::vector<std::string> split(const std::string&s,char delimiter=','){
    std::vector<std::string> result;std::istringstream in(s);std::string t;
    while(std::getline(in,t,delimiter)){if(t.empty())throw std::invalid_argument("empty list item");result.push_back(t);}
    if(result.empty())throw std::invalid_argument("empty list");return result;
}
Options parse(int argc,char**argv){
    Options o;
    for(int i=1;i<argc;++i){std::string key=argv[i];auto value=[&]{if(++i>=argc)throw std::invalid_argument("missing "+key);return std::string(argv[i]);};
        if(key=="--mode")o.mode=value();else if(key=="--scenario")o.scenario=value();else if(key=="--output")o.output=value();
        else if(key=="--counts"){o.counts.clear();for(auto&s:split(value()))o.counts.push_back(std::stoi(s));}
        else if(key=="--cases")for(auto&s:split(value())){auto fields=split(s,':');if(fields.size()!=3)throw std::invalid_argument("case must be variant:block:theta");o.cases.push_back({fields[0],std::stoi(fields[1]),std::stof(fields[2]),s});}
        else if(key=="--reps")o.reps=std::stoi(value());else if(key=="--batch-steps")o.k=std::stoi(value());
        else if(key=="--samples")o.samples=std::stoi(value());else if(key=="--min-ms")o.minMs=std::stod(value());
        else if(key=="--warm-ms")o.warmMs=std::stod(value());else if(key=="--order-seed")o.orderSeed=std::stoul(value());
        else if(key=="--help"){std::cout<<"nbody_gpu_recheck --mode bench|accuracy|info --counts N --scenario plummer|disk|collapse\n"
            <<"--cases orig-naive:256:0,packed-tiled:128:0,bh:256:0.5 --batch-steps 4 --min-ms 1000 --warm-ms 500 --reps 10 --output FILE\n"
            <<"Every sample continues until its ACTUAL timed spans meet --min-ms. Reset/upload/download are excluded.\n";std::exit(0);}
        else throw std::invalid_argument("unknown option: "+key);
    }
    if(o.mode!="bench"&&o.mode!="accuracy"&&o.mode!="info")throw std::invalid_argument("unknown mode");
    if(o.reps<1||o.k<1||o.k>1024||o.samples<1||!(o.minMs>0)||!std::isfinite(o.minMs)||!(o.warmMs>=0)||!std::isfinite(o.warmMs))throw std::invalid_argument("invalid benchmark settings");
    for(int n:o.counts)if(n<1||n>1048576)throw std::invalid_argument("count must be 1..1048576");
    if(o.cases.empty())o.cases={{"orig-naive",256,0,"orig-naive:256:0"},{"packed-tiled",256,0,"packed-tiled:256:0"},{"fused",256,0,"fused:256:0"},{"bh",256,.5f,"bh:256:0.5"}};
    std::vector<std::string> labels;
    for(auto&c:o.cases){if(std::find(labels.begin(),labels.end(),c.label)!=labels.end())throw std::invalid_argument("duplicate case label");labels.push_back(c.label);
        if(c.block!=64&&c.block!=128&&c.block!=256&&c.block!=512)throw std::invalid_argument("unsupported block size");
        if(!(c.theta>=0)||!std::isfinite(c.theta)||(c.variant!="bh"&&c.theta!=0))throw std::invalid_argument("invalid theta");}
    return o;
}
void finite(const nbody::ParticleState&state){for(const auto&p:state)
    if(!std::isfinite(p.position.x)||!std::isfinite(p.position.y)||!std::isfinite(p.position.z)||
       !std::isfinite(p.velocity.x)||!std::isfinite(p.velocity.y)||!std::isfinite(p.velocity.z)||!std::isfinite(p.mass))
        throw std::runtime_error("non-finite particle state");}
void warm(nbody::Solver&s,nbody::ParticleState&state,const Options&o){auto start=Clock::now();do{s.step(state,o.physics);}while(std::chrono::duration<double,std::milli>(Clock::now()-start).count()<o.warmMs);}
nbody::gpu_benchmark::Batch batch(nbody::Solver&s,nbody::ParticleState&state,const nbody::ParticleState&initial,const Options&o){
    state=initial;s.upload(state,o.physics);s.step(state,o.physics);s.step(state,o.physics);
    nbody::gpu_benchmark::Batch b;
    const auto start=Clock::now();
    for(int k=0;k<o.k;++k){s.step(state,o.physics);auto t=s.timings();b.buildMs+=t.treeBuildSeconds*1000;
        b.forceMs+=(t.forceSeconds-t.treeBuildSeconds)*1000;b.integrationMs+=t.integrationSeconds*1000;
        b.gpuMs+=(t.forceSeconds+t.integrationSeconds)*1000;++b.steps;}
    b.wallMs=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return b;
}
void benchmark(const Options&o){
    std::ofstream out(o.output);if(!out)throw std::runtime_error("cannot open output");
    out<<"sequence,round,particles,scenario,case,variant,block,theta,steps_per_batch,pilot_batches,batches,timed_steps,timed_wall_ms,minimum_timed_ms,wall_ms,build_ms,force_ms,integration_ms,gpu_ms,order_seed\n"<<std::setprecision(17);
    int sequence=0;
    for(int n:o.counts){auto initial=nbody::createInitialState(o.scenario,n,42,1,.05f);
        struct Runner{Case c;std::unique_ptr<nbody::Solver> solver;nbody::ParticleState state;std::uint64_t pilotBatches=1;};
        std::vector<Runner> runners;
        for(auto&c:o.cases){Runner r;r.c=c;r.solver=nbody::makeGpuVariantSolver(c.variant,c.block,c.theta);r.state=initial;
            r.solver->upload(r.state,o.physics);warm(*r.solver,r.state,o);auto pilot=batch(*r.solver,r.state,initial,o);
            const double batches=std::ceil(o.minMs/pilot.wallMs);if(!std::isfinite(batches)||batches>1e8)throw std::runtime_error("unreasonable pilot");
            r.pilotBatches=static_cast<std::uint64_t>(std::max(1.,batches));runners.push_back(std::move(r));}
        std::vector<int> order(runners.size());std::iota(order.begin(),order.end(),0);std::mt19937 gen(o.orderSeed);std::shuffle(order.begin(),order.end(),gen);
        for(int round=0;round<o.reps;++round){auto schedule=order;if(round>=2)std::rotate(schedule.begin(),schedule.begin()+((round/2)*7)%schedule.size(),schedule.end());if(round%2)std::reverse(schedule.begin(),schedule.end());
            for(int index:schedule){auto&r=runners[index];r.state=initial;r.solver->upload(r.state,o.physics);warm(*r.solver,r.state,o);
                auto measured=nbody::gpu_benchmark::measureAtLeast(o.k,o.minMs,r.pilotBatches,[&]{return batch(*r.solver,r.state,initial,o);});
                // Validation readback is deliberately outside measured spans.
                r.solver->synchronize(r.state);finite(r.state);
                if(measured.wallMs<o.minMs)throw std::runtime_error("actual sample shorter than requested minimum");
                out<<++sequence<<','<<round+1<<','<<n<<','<<o.scenario<<','<<r.c.label<<','<<r.c.variant<<','<<r.c.block<<','<<r.c.theta<<','<<o.k<<','<<r.pilotBatches<<','<<measured.batches<<','<<measured.steps<<','<<measured.wallMs<<','<<o.minMs<<','<<measured.wallMs/measured.steps<<','<<measured.buildMs/measured.steps<<','<<measured.forceMs/measured.steps<<','<<measured.integrationMs/measured.steps<<','<<measured.gpuMs/measured.steps<<','<<o.orderSeed<<'\n';
                out.flush();if(!out)throw std::runtime_error("output write failed");
                std::cout<<"SAMPLE "<<sequence<<" round="<<round+1<<" N="<<n<<" case="<<r.c.label<<" wall_ms="<<measured.wallMs/measured.steps<<" actual_timed_ms="<<measured.wallMs<<std::endl;
            }}
    }
    std::cout<<"COMPLETE samples="<<sequence<<" no_samples_discarded actual_minimum_enforced=true\n";
}
D3 reference(const nbody::ParticleState&state,int i){D3 result{};auto target=state[i].position;
    for(std::size_t j=0;j<state.size();++j)if(j!=static_cast<std::size_t>(i)){auto s=state[j];double dx=double(s.position.x)-target.x,dy=double(s.position.y)-target.y,dz=double(s.position.z)-target.z;
        double d2=dx*dx+dy*dy+dz*dz+.05*.05,scale=double(s.mass)/(d2*std::sqrt(d2));result[0]+=dx*scale;result[1]+=dy*scale;result[2]+=dz*scale;}return result;}
void accuracy(const Options&o){
    std::ofstream out(o.output);if(!out)throw std::runtime_error("cannot open accuracy output");
    out<<"particles,scenario,theta,block,sampled_targets,nrms_force_error,median_relative_error,p95_relative_error,max_relative_error\n"<<std::setprecision(17);
    for(int n:o.counts){auto initial=nbody::createInitialState(o.scenario,n,42,1,.05f);std::vector<int>ids(n);std::iota(ids.begin(),ids.end(),0);std::mt19937 rng(12345);std::shuffle(ids.begin(),ids.end(),rng);ids.resize(std::min(n,o.samples));
        std::vector<D3> refs;double norm=0;for(int id:ids){auto a=reference(initial,id);refs.push_back(a);for(double x:a)norm+=x*x;}
        const double floor=std::max(1e-12,1e-6*std::sqrt(norm/ids.size()));
        for(auto&c:o.cases){if(c.variant!="bh")continue;auto solver=nbody::makeGpuVariantSolver(c.variant,c.block,c.theta);auto a=solver->accelerations(initial,o.physics);double err2=0;std::vector<double>rel;
            for(std::size_t k=0;k<ids.size();++k){const auto got=a[ids[k]];const auto ref=refs[k];double e=(got.x-ref[0])*(got.x-ref[0])+(got.y-ref[1])*(got.y-ref[1])+(got.z-ref[2])*(got.z-ref[2]);double d=ref[0]*ref[0]+ref[1]*ref[1]+ref[2]*ref[2];err2+=e;rel.push_back(std::sqrt(e)/std::max(floor,std::sqrt(d)));}
            std::sort(rel.begin(),rel.end());auto quant=[&](double q){double x=q*(rel.size()-1);auto i=static_cast<std::size_t>(x);return rel[i]+(rel[std::min(i+1,rel.size()-1)]-rel[i])*(x-i);};
            double nrms=std::sqrt(err2/std::max(norm,1e-30));if(!std::isfinite(nrms))throw std::runtime_error("non-finite accuracy result");
            out<<n<<','<<o.scenario<<','<<c.theta<<','<<c.block<<','<<ids.size()<<','<<nrms<<','<<quant(.5)<<','<<quant(.95)<<','<<rel.back()<<'\n';out.flush();if(!out)throw std::runtime_error("accuracy write failed");
        }}
    std::cout<<"COMPLETE accuracy: initial snapshot vs independent CPU FP64; not a timing benchmark\n";
}
}
int main(int argc,char**argv){try{auto o=parse(argc,argv);if(!nbody::cudaBackendAvailable())throw std::runtime_error("GPU required; run this executable inside a GPU Slurm job");std::cout<<nbody::hardwareDescription()<<std::endl;
    if(o.mode=="bench")benchmark(o);else if(o.mode=="accuracy")accuracy(o);
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
