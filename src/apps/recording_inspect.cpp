#include "nbody/Trajectory.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
int main(int argc,char**argv){try{
    if(argc!=2)throw std::invalid_argument("usage: nbody_recording_inspect FILE.nbody");
    nbody::TrajectoryReader r(argv[1]);auto&m=r.metadata();
    if(!m.frameCount||!m.particleCount)throw std::runtime_error("empty recording");
    for(std::uint64_t f=0;f<m.frameCount;++f){auto frame=r.readFrame(f);if(frame.size()!=m.particleCount)throw std::runtime_error("frame size mismatch");for(auto p:frame)if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))throw std::runtime_error("non-finite recorded position");}
    std::cout<<"{\"frames\":"<<m.frameCount<<",\"particles\":"<<m.particleCount<<",\"last_step\":"<<r.stepIndex(m.frameCount-1)<<",\"backend\":\""<<m.backend<<"\",\"finite\":true}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
