#include "nbody/GpuBenchmarkProtocol.h"
#include "nbody/Solver.h"
#include <iostream>
#include <limits>
#include <stdexcept>
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main(){using namespace nbody::gpu_benchmark;try{
    int calls=0;
    // A too-optimistic pilot must not stop a sample at only 400 ms.
    auto s=measureAtLeast(4,1000,1,[&]{++calls;Batch b;b.steps=4;b.wallMs=400;b.forceMs=300;b.gpuMs=350;return b;});
    require(calls==3&&s.steps==12&&s.wallMs==1200&&s.forceMs==900,"actual minimum/accumulation failed");
    calls=0;s=measureAtLeast(4,1000,2,[&]{++calls;Batch b;b.steps=4;b.wallMs=1001;return b;});
    require(calls==2&&s.batches==2,"pilot minimum ignored");
    for(int invalid=0;invalid<3;++invalid){bool rejected=false;try{
        measureAtLeast(4,1000,1,[&]{Batch b;b.steps=invalid==0?3:4;b.wallMs=invalid==1?0:500;
            if(invalid==2)b.gpuMs=std::numeric_limits<double>::quiet_NaN();return b;});
    }catch(const std::runtime_error&){rejected=true;}require(rejected,"invalid batch accepted");}
    using nbody::Backend;
    for(auto b:{Backend::CudaNaive,Backend::CudaTiled,Backend::CudaPackedNaive,Backend::CudaPackedTiled,Backend::CudaFused,Backend::CudaBarnesHut})
        require(nbody::parseBackend(nbody::backendName(b))==b,"backend roundtrip failed");
    std::cout<<"PASS actual-minimum stop, fixed K, accumulation, invalid measurements, GPU backend names\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
