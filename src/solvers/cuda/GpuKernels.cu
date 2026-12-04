/*
 * CUDA force kernel organization informed by Jason-NBody/cuda/nbody_cuda.cu.
 * Upstream: MarcVivas/N-body, MIT License, Copyright (c) 2023 MarcVivas.
 * See LICENSE.txt for the complete license terms.
 */
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "nbody/detail/GpuKernels.h"
extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);
extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);
namespace nbody::gpu_detail {
namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T>
void alloc(T*& p, std::size_t n) {
    if (n)
        ck(cudaMalloc(reinterpret_cast<void**>(&p), sizeof(T) * n), "cudaMalloc");
}
__device__ __forceinline__ void add(float4 t, float4 s, float mass, float g, float eps2, float& ax,
                                    float& ay, float& az) {
    float dx = s.x - t.x, dy = s.y - t.y, dz = s.z - t.z;
    float inv = rsqrtf(dx * dx + dy * dy + dz * dz + eps2);
    float scale = g * mass * inv * inv * inv;
    ax += dx * scale;
    ay += dy * scale;
    az += dz * scale;
}
// Baseline kernel bodies retain the original layout, self branch and arithmetic.
__global__ void originalNaive(const float4* pos, const float* mass, float4* acc, int n, float g,
                              float eps2) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(n))
        return;
    float4 t = pos[i];
    float ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; ++j) {
        if (i == unsigned(j))
            continue;
        float4 s = pos[j];
        add(t, s, mass[j], g, eps2, ax, ay, az);
    }
    acc[i] = make_float4(ax, ay, az, 0);
}
template <int B>
__global__ void originalTiled(const float4* pos, const float* mass, float4* acc, int n, float g,
                              float eps2) {
    __shared__ float4 tile[B];
    __shared__ float mt[B];
    unsigned i = blockIdx.x * B + threadIdx.x, lane = threadIdx.x;
    bool valid = i < unsigned(n);
    float4 t = valid ? pos[i] : make_float4(0, 0, 0, 0);
    float ax = 0, ay = 0, az = 0;
    for (unsigned base = 0; base < unsigned(n); base += B) {
        unsigned j = base + lane;
        tile[lane] = j < unsigned(n) ? pos[j] : make_float4(0, 0, 0, 0);
        mt[lane] = j < unsigned(n) ? mass[j] : 0;
        __syncthreads();
        unsigned count = min(unsigned(B), unsigned(n) - base);
        if (valid) {
#pragma unroll 4
            for (unsigned k = 0; k < count; ++k) {
                if (base + k != i)
                    add(t, tile[k], mt[k], g, eps2, ax, ay, az);
            }
        }
        __syncthreads();
    }
    if (valid)
        acc[i] = make_float4(ax, ay, az, 0);
}
template <bool Branchless>
__global__ void packedNaive(const float4* __restrict__ pos, float4* __restrict__ acc, int n,
                            float g, float eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float4 t = pos[i];
    float ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; ++j) {
        if (!Branchless && i == j)
            continue;
        float4 s = pos[j];
        add(t, s, s.w, g, eps2, ax, ay, az);
    }
    acc[i] = make_float4(ax, ay, az, 0);
}
template <int R>
__global__ void registerBlocked(const float4* __restrict__ pos, float4* __restrict__ acc, int n,
                                float g, float eps2) {
    int first = blockIdx.x * blockDim.x * R + threadIdx.x;
    float4 t[R];
    float ax[R], ay[R], az[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int i = first + r * blockDim.x;
        t[r] = i < n ? pos[i] : make_float4(0, 0, 0, 0);
        ax[r] = ay[r] = az[r] = 0;
    }
    for (int j = 0; j < n; ++j) {
        float4 s = pos[j];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (first + r * blockDim.x < n)
                add(t[r], s, s.w, g, eps2, ax[r], ay[r], az[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int i = first + r * blockDim.x;
        if (i < n)
            acc[i] = make_float4(ax[r], ay[r], az[r], 0);
    }
}
template <int B, int R>
__global__ void packedTile(const float4* __restrict__ pos, float4* __restrict__ acc, int n, float g,
                           float eps2) {
    __shared__ float4 tile[B];
    int first = blockIdx.x * B * R + threadIdx.x;
    float4 t[R];
    float ax[R], ay[R], az[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int i = first + r * B;
        t[r] = i < n ? pos[i] : make_float4(0, 0, 0, 0);
        ax[r] = ay[r] = az[r] = 0;
    }
    for (int base = 0; base < n; base += B) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = j < n ? pos[j] : make_float4(0, 0, 0, 0);
        __syncthreads();
        int count = min(B, n - base);
#pragma unroll 4
        for (int k = 0; k < count; ++k) {
            float4 s = tile[k];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (first + r * B < n)
                    add(t[r], s, s.w, g, eps2, ax[r], ay[r], az[r]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int i = first + r * B;
        if (i < n)
            acc[i] = make_float4(ax[r], ay[r], az[r], 0);
    }
}
__global__ void warpShuffle(const float4* __restrict__ pos, float4* __restrict__ acc, int n,
                            float g, float eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    bool valid = i < n;
    float4 t = valid ? pos[i] : make_float4(0, 0, 0, 0);
    float ax = 0, ay = 0, az = 0;
    for (int base = 0; base < n; base += 32) {
        int j = base + lane;
        float4 own = j < n ? pos[j] : make_float4(0, 0, 0, 0);
        int count = min(32, n - base);
#pragma unroll 4
        for (int k = 0; k < count; ++k) {
            float4 s =
                make_float4(__shfl_sync(0xffffffff, own.x, k), __shfl_sync(0xffffffff, own.y, k),
                            __shfl_sync(0xffffffff, own.z, k), __shfl_sync(0xffffffff, own.w, k));
            if (valid)
                add(t, s, s.w, g, eps2, ax, ay, az);
        }
    }
    if (valid)
        acc[i] = make_float4(ax, ay, az, 0);
}
__global__ void soaForce(const float* __restrict__ x, const float* __restrict__ y,
                         const float* __restrict__ z, const float* __restrict__ m,
                         float4* __restrict__ a, int n, float g, float eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float4 t = make_float4(x[i], y[i], z[i], 0);
    float ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; ++j) {
        float4 s = make_float4(x[j], y[j], z[j], m[j]);
        add(t, s, m[j], g, eps2, ax, ay, az);
    }
    a[i] = make_float4(ax, ay, az, 0);
}
__global__ void integrate(float4* p, float4* v, const float4* a, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float4 q = p[i], u = v[i], f = a[i];
    u.x += f.x * dt;
    u.y += f.y * dt;
    u.z += f.z * dt;
    q.x += u.x * dt;
    q.y += u.y * dt;
    q.z += u.z * dt;
    p[i] = q;
    v[i] = u;
}
__global__ void integrateSoa(float* x, float* y, float* z, float4* v, const float4* a, int n,
                             float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float4 u = v[i], f = a[i];
    u.x += f.x * dt;
    u.y += f.y * dt;
    u.z += f.z * dt;
    x[i] += u.x * dt;
    y[i] += u.y * dt;
    z[i] += u.z * dt;
    v[i] = u;
}
__global__ void fusedStep(const float4* __restrict__ pos, float4* __restrict__ next,
                          float4* __restrict__ vel, int n, float g, float eps2, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float4 t = pos[i];
    float ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; ++j) {
        float4 s = pos[j];
        add(t, s, s.w, g, eps2, ax, ay, az);
    }
    float4 v = vel[i];
    v.x += ax * dt;
    v.y += ay * dt;
    v.z += az * dt;
    t.x += v.x * dt;
    t.y += v.y * dt;
    t.z += v.z * dt;
    next[i] = t;
    vel[i] = v;
}
// GPU-resident Barnes-Hut using a Morton-sorted, balanced binary spatial tree.
// This is not a traditional eight-child octree and not the Karras radix topology.
__global__ void boundsPart(const float4* p, int n, float4* lo, float4* hi) {
    __shared__ float4 l[256], h[256];
    int t = threadIdx.x;
    float4 a = make_float4(INFINITY, INFINITY, INFINITY, 0),
           b = make_float4(-INFINITY, -INFINITY, -INFINITY, 0);
    for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256) {
        float4 q = p[i];
        a.x = fminf(a.x, q.x);
        a.y = fminf(a.y, q.y);
        a.z = fminf(a.z, q.z);
        b.x = fmaxf(b.x, q.x);
        b.y = fmaxf(b.y, q.y);
        b.z = fmaxf(b.z, q.z);
    }
    l[t] = a;
    h[t] = b;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (t < s) {
            l[t].x = fminf(l[t].x, l[t + s].x);
            l[t].y = fminf(l[t].y, l[t + s].y);
            l[t].z = fminf(l[t].z, l[t + s].z);
            h[t].x = fmaxf(h[t].x, h[t + s].x);
            h[t].y = fmaxf(h[t].y, h[t + s].y);
            h[t].z = fmaxf(h[t].z, h[t + s].z);
        }
        __syncthreads();
    }
    if (t == 0) {
        lo[blockIdx.x] = l[0];
        hi[blockIdx.x] = h[0];
    }
}
__global__ void boundsFinal(const float4* lo, const float4* hi, int count, float4* bounds) {
    __shared__ float4 l[256], h[256];
    int t = threadIdx.x;
    float4 a = make_float4(INFINITY, INFINITY, INFINITY, 0),
           b = make_float4(-INFINITY, -INFINITY, -INFINITY, 0);
    for (int i = t; i < count; i += 256) {
        float4 q = lo[i], r = hi[i];
        a.x = fminf(a.x, q.x);
        a.y = fminf(a.y, q.y);
        a.z = fminf(a.z, q.z);
        b.x = fmaxf(b.x, r.x);
        b.y = fmaxf(b.y, r.y);
        b.z = fmaxf(b.z, r.z);
    }
    l[t] = a;
    h[t] = b;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (t < s) {
            l[t].x = fminf(l[t].x, l[t + s].x);
            l[t].y = fminf(l[t].y, l[t + s].y);
            l[t].z = fminf(l[t].z, l[t + s].z);
            h[t].x = fmaxf(h[t].x, h[t + s].x);
            h[t].y = fmaxf(h[t].y, h[t + s].y);
            h[t].z = fmaxf(h[t].z, h[t + s].z);
        }
        __syncthreads();
    }
    if (t == 0) {
        bounds[0] = l[0];
        bounds[1] = h[0];
    }
}
__device__ __forceinline__ unsigned long long expand21(unsigned v) {
    unsigned long long x = v & 0x1fffff;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
    x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2)) & 0x1249249249249249ULL;
    return x;
}
__global__ void mortonKeys(const float4* p, int n, const float4* bounds, unsigned long long* keys,
                           int* ids) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float4 lo = bounds[0], hi = bounds[1], q = p[i];
    float size = fmaxf(1e-10f, fmaxf(hi.x - lo.x, fmaxf(hi.y - lo.y, hi.z - lo.z)));
    unsigned x = unsigned(fminf(1.f, fmaxf(0.f, (q.x - lo.x) / size)) * 2097151.f),
             y = unsigned(fminf(1.f, fmaxf(0.f, (q.y - lo.y) / size)) * 2097151.f),
             z = unsigned(fminf(1.f, fmaxf(0.f, (q.z - lo.z) / size)) * 2097151.f);
    keys[i] = (expand21(x) << 2) | (expand21(y) << 1) | expand21(z);
    ids[i] = i;
}
__global__ void escapeLinks(int* escape, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int cur = i;
    while (cur > 0 && (cur & 1) == 0)
        cur = (cur - 1) / 2;
    escape[i] = cur == 0 ? -1 : cur + 1;
}
__global__ void treeLeaves(const float4* p, const int* ids, int n, int base, float4* com,
                           float4* lo, float4* hi, int2* range) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= base)
        return;
    int node = base - 1 + rank;
    if (rank < n) {
        float4 q = p[ids[rank]];
        com[node] = q;
        lo[node] = hi[node] = make_float4(q.x, q.y, q.z, 0);
        range[node] = make_int2(rank, rank + 1);
    } else {
        com[node] = make_float4(0, 0, 0, 0);
        lo[node] = make_float4(INFINITY, INFINITY, INFINITY, 0);
        hi[node] = make_float4(-INFINITY, -INFINITY, -INFINITY, 0);
        range[node] = make_int2(n, n);
    }
}
__global__ void aggregateLevel(int first, int count, float4* com, float4* lo, float4* hi,
                               int2* range) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count)
        return;
    int node = first + k, left = 2 * node + 1, right = left + 1;
    float4 a = com[left], b = com[right];
    float mass = a.w + b.w;
    com[node] = mass > 0
                    ? make_float4((a.x * a.w + b.x * b.w) / mass, (a.y * a.w + b.y * b.w) / mass,
                                  (a.z * a.w + b.z * b.w) / mass, mass)
                    : make_float4(0, 0, 0, 0);
    float4 l = lo[left], r = lo[right], u = hi[left], v = hi[right];
    lo[node] = make_float4(fminf(l.x, r.x), fminf(l.y, r.y), fminf(l.z, r.z), 0);
    hi[node] = make_float4(fmaxf(u.x, v.x), fmaxf(u.y, v.y), fmaxf(u.z, v.z), 0);
    range[node] = make_int2(min(range[left].x, range[right].x), max(range[left].y, range[right].y));
}
__global__ void barnesHut(const float4* __restrict__ p, const int* __restrict__ ids,
                          const float4* __restrict__ com, const float4* __restrict__ lo,
                          const float4* __restrict__ hi, const int2* __restrict__ range,
                          const int* __restrict__ escape, float4* __restrict__ acc, int n,
                          int leafBase, float theta2, float g, float eps2) {
    int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= n)
        return;
    int id = ids[rank];
    float4 target = p[id];
    float ax = 0, ay = 0, az = 0;
    int node = 0;
    // Morton-order target assignment reduces spatial incoherence within a warp.
    while (node >= 0) {
        float4 source = com[node];
        if (source.w == 0) {
            node = escape[node];
            continue;
        }
        bool leaf = node >= leafBase;
        if (leaf) {
            if (node - leafBase != rank)
                add(target, source, source.w, g, eps2, ax, ay, az);
            node = escape[node];
            continue;
        }
        float dx = source.x - target.x, dy = source.y - target.y, dz = source.z - target.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float4 a = lo[node], b = hi[node];
        float size = fmaxf(b.x - a.x, fmaxf(b.y - a.y, b.z - a.z));
        int2 r = range[node];
        bool contains = r.x <= rank && rank < r.y;
        if (!contains && size * size < theta2 * d2) {
            add(target, source, source.w, g, eps2, ax, ay, az);
            node = escape[node];
        } else
            node = 2 * node + 1;
    }
    acc[id] = make_float4(ax, ay, az, 0);
}
}  // namespace
struct Solver::Impl {
    int n, base = 1, depth = 0, parts = 0;
    Config c;
    bool soa = false, bh = false;
    float4 *p = nullptr, *next = nullptr, *v = nullptr, *a = nullptr;
    float *m = nullptr, *x = nullptr, *y = nullptr, *z = nullptr;
    float4 *plow = nullptr, *phigh = nullptr, *bounds = nullptr, *com = nullptr, *lo = nullptr,
           *hi = nullptr;
    int *idIn = nullptr, *idSorted = nullptr, *escape = nullptr;
    int2* range = nullptr;
    unsigned long long *keysIn = nullptr, *keysSorted = nullptr;
    void* sortTemp = nullptr;
    std::size_t sortBytes = 0;
    cudaEvent_t start = nullptr, built = nullptr, forced = nullptr, done = nullptr;
    Timings t;
    Impl(std::size_t count, Config cfg) : n(int(count)), c(std::move(cfg)) {
        if (count > std::size_t(INT_MAX / 4))
            throw std::invalid_argument("particle count too large");
        if (c.block != 64 && c.block != 128 && c.block != 256 && c.block != 512)
            throw std::invalid_argument("block must be 64,128,256,512");
        auto names = variants();
        if (std::find(names.begin(), names.end(), c.variant) == names.end())
            throw std::invalid_argument("unknown variant");
        if (!(c.softening > 0) || !std::isfinite(c.softening) || !(c.dt > 0) ||
            !std::isfinite(c.dt) || !(c.gravity >= 0) || !std::isfinite(c.gravity) ||
            !(c.theta >= 0) || !std::isfinite(c.theta))
            throw std::invalid_argument("invalid physical parameter");
        soa = c.variant == "soa";
        bh = c.variant == "bh";
        try {
            alloc(p, n);
            alloc(v, n);
            alloc(a, n);
            alloc(m, n);
            if (c.variant == "fused")
                alloc(next, n);
            if (soa) {
                alloc(x, n);
                alloc(y, n);
                alloc(z, n);
            }
            ck(cudaEventCreate(&start), "event");
            ck(cudaEventCreate(&built), "event");
            ck(cudaEventCreate(&forced), "event");
            ck(cudaEventCreate(&done), "event");
            if (bh && n) {
                while (base < n) {
                    base *= 2;
                    ++depth;
                }
                parts = std::min(1024, (n + 255) / 256);
                alloc(plow, parts);
                alloc(phigh, parts);
                alloc(bounds, 2);
                alloc(keysIn, n);
                alloc(keysSorted, n);
                alloc(idIn, n);
                alloc(idSorted, n);
                alloc(com, 2 * base - 1);
                alloc(lo, 2 * base - 1);
                alloc(hi, 2 * base - 1);
                alloc(range, 2 * base - 1);
                alloc(escape, 2 * base - 1);
                escapeLinks<<<(2 * base + 254) / 256, 256>>>(escape, 2 * base - 1);
                ck(cudaGetLastError(), "escape links");
                ck(cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, keysIn, keysSorted, idIn,
                                                   idSorted, n, 0, 63),
                   "sort size");
                ck(cudaMalloc(&sortTemp, sortBytes), "sort scratch");
            }
        } catch (...) {
            release();
            throw;
        }
    }
    void release() {
        for (void* q : {static_cast<void*>(p),
                        static_cast<void*>(next),
                        static_cast<void*>(v),
                        static_cast<void*>(a),
                        static_cast<void*>(m),
                        static_cast<void*>(x),
                        static_cast<void*>(y),
                        static_cast<void*>(z),
                        static_cast<void*>(plow),
                        static_cast<void*>(phigh),
                        static_cast<void*>(bounds),
                        static_cast<void*>(keysIn),
                        static_cast<void*>(keysSorted),
                        static_cast<void*>(idIn),
                        static_cast<void*>(idSorted),
                        static_cast<void*>(com),
                        static_cast<void*>(lo),
                        static_cast<void*>(hi),
                        static_cast<void*>(range),
                        static_cast<void*>(escape),
                        sortTemp})
            if (q)
                cudaFree(q);
        for (auto e : {start, built, forced, done})
            if (e)
                cudaEventDestroy(e);
    }
    ~Impl() {
        release();
    }
    void build() {
        if (!bh || !n)
            return;
        boundsPart<<<parts, 256>>>(p, n, plow, phigh);
        boundsFinal<<<1, 256>>>(plow, phigh, parts, bounds);
        mortonKeys<<<(n + 255) / 256, 256>>>(p, n, bounds, keysIn, idIn);
        ck(cub::DeviceRadixSort::SortPairs(sortTemp, sortBytes, keysIn, keysSorted, idIn, idSorted,
                                           n, 0, 63),
           "Morton sort");
        treeLeaves<<<(base + 255) / 256, 256>>>(p, idSorted, n, base, com, lo, hi, range);
        for (int level = depth - 1; level >= 0; --level) {
            int count = 1 << level;
            aggregateLevel<<<(count + 255) / 256, 256>>>(count - 1, count, com, lo, hi, range);
        }
        ck(cudaGetLastError(), "tree build");
    }
    template <int B>
    void tiled() {
        int r = c.variant == "tile-reg2" ? 2 : c.variant == "tile-reg4" ? 4 : 1;
        int groups = (n + B * r - 1) / (B * r);
        if (c.variant == "orig-tiled")
            originalTiled<B>
                <<<(n + B - 1) / B, B>>>(p, m, a, n, c.gravity, c.softening * c.softening);
        else if (r == 2)
            packedTile<B, 2><<<groups, B>>>(p, a, n, c.gravity, c.softening * c.softening);
        else if (r == 4)
            packedTile<B, 4><<<groups, B>>>(p, a, n, c.gravity, c.softening * c.softening);
        else
            packedTile<B, 1><<<groups, B>>>(p, a, n, c.gravity, c.softening * c.softening);
    }
    void launchForce() {
        int groups = (n + c.block - 1) / c.block;
        float eps2 = c.softening * c.softening;
        if (c.variant == "orig-naive")
            originalNaive<<<groups, c.block>>>(p, m, a, n, c.gravity, eps2);
        else if (c.variant == "packed-naive")
            packedNaive<false><<<groups, c.block>>>(p, a, n, c.gravity, eps2);
        else if (c.variant == "branchless" || c.variant == "fused")
            packedNaive<true><<<groups, c.block>>>(p, a, n, c.gravity, eps2);
        else if (c.variant == "reg2")
            registerBlocked<2>
                <<<(n + c.block * 2 - 1) / (c.block * 2), c.block>>>(p, a, n, c.gravity, eps2);
        else if (c.variant == "reg4")
            registerBlocked<4>
                <<<(n + c.block * 4 - 1) / (c.block * 4), c.block>>>(p, a, n, c.gravity, eps2);
        else if (c.variant == "shuffle")
            warpShuffle<<<groups, c.block>>>(p, a, n, c.gravity, eps2);
        else if (soa)
            soaForce<<<groups, c.block>>>(x, y, z, m, a, n, c.gravity, eps2);
        else if (bh)
            barnesHut<<<groups, c.block>>>(p, idSorted, com, lo, hi, range, escape, a, n, base - 1,
                                           c.theta * c.theta, c.gravity, eps2);
        else {
            switch (c.block) {
                case 64:
                    tiled<64>();
                    break;
                case 128:
                    tiled<128>();
                    break;
                case 256:
                    tiled<256>();
                    break;
                case 512:
                    tiled<512>();
                    break;
            }
        }
        ck(cudaGetLastError(), "force launch");
    }
    void run(bool step) {
        t = {};
        if (!n)
            return;
        ck(cudaEventRecord(start), "start");
        if (bh) {
            build();
            ck(cudaEventRecord(built), "built");
        }
        bool fused = step && c.variant == "fused";
        if (fused) {
            fusedStep<<<(n + c.block - 1) / c.block, c.block>>>(p, next, v, n, c.gravity,
                                                                c.softening * c.softening, c.dt);
            std::swap(p, next);
        } else
            launchForce();
        ck(cudaEventRecord(forced), "forced");
        if (step && !fused) {
            if (soa)
                integrateSoa<<<(n + c.block - 1) / c.block, c.block>>>(x, y, z, v, a, n, c.dt);
            else
                integrate<<<(n + c.block - 1) / c.block, c.block>>>(p, v, a, n, c.dt);
            ck(cudaGetLastError(), "integration launch");
        }
        ck(cudaEventRecord(done), "done");
        ck(cudaEventSynchronize(done), "wait");
        float buildMs = 0, forceMs = 0, totalMs = 0;
        if (bh)
            ck(cudaEventElapsedTime(&buildMs, start, built), "build time");
        ck(cudaEventElapsedTime(&forceMs, bh ? built : start, forced), "force time");
        ck(cudaEventElapsedTime(&totalMs, start, done), "total time");
        t = {buildMs, forceMs, std::max(0.f, totalMs - buildMs - forceMs), totalMs};
    }
};
Solver::Solver(std::size_t n, Config c) : p(std::make_unique<Impl>(n, std::move(c))) {
}
Solver::~Solver() = default;
void Solver::reset(const nbody::ParticleState& state) {
    if (state.size() != std::size_t(p->n))
        throw std::invalid_argument("reset size mismatch");
    if (!p->n)
        return;
    std::vector<float4> pos(p->n), vel(p->n);
    std::vector<float> mass(p->n), x(p->n), y(p->n), z(p->n);
    for (int i = 0; i < p->n; ++i) {
        auto& q = state[i];
        if (!std::isfinite(q.position.x) || !std::isfinite(q.position.y) ||
            !std::isfinite(q.position.z) || !std::isfinite(q.velocity.x) ||
            !std::isfinite(q.velocity.y) || !std::isfinite(q.velocity.z) || !(q.mass >= 0) ||
            !std::isfinite(q.mass))
            throw std::invalid_argument("invalid particle");
        pos[i] = make_float4(q.position.x, q.position.y, q.position.z, q.mass);
        vel[i] = make_float4(q.velocity.x, q.velocity.y, q.velocity.z, 0);
        mass[i] = q.mass;
        x[i] = q.position.x;
        y[i] = q.position.y;
        z[i] = q.position.z;
    }
    ck(cudaMemcpy(p->p, pos.data(), pos.size() * sizeof(float4), cudaMemcpyHostToDevice),
       "upload position");
    ck(cudaMemcpy(p->v, vel.data(), vel.size() * sizeof(float4), cudaMemcpyHostToDevice),
       "upload velocity");
    ck(cudaMemcpy(p->m, mass.data(), mass.size() * sizeof(float), cudaMemcpyHostToDevice),
       "upload mass");
    if (p->soa) {
        ck(cudaMemcpy(p->x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice),
           "upload x");
        ck(cudaMemcpy(p->y, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice),
           "upload y");
        ck(cudaMemcpy(p->z, z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice),
           "upload z");
    }
}
void Solver::configurePhysics(float gravity, float softening, float dt) {
    if (!(gravity >= 0) || !std::isfinite(gravity) || !(softening > 0) ||
        !std::isfinite(softening) || !(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("invalid GPU physics parameters");
    p->c.gravity = gravity;
    p->c.softening = softening;
    p->c.dt = dt;
}
void Solver::force() {
    p->run(false);
}
void Solver::step() {
    p->run(true);
}
Timings Solver::timings() const {
    return p->t;
}
nbody::ParticleState Solver::download() const {
    nbody::ParticleState s(p->n);
    if (!p->n)
        return s;
    std::vector<float4> pos(p->n), vel(p->n);
    std::vector<float> mass(p->n);
    ck(cudaMemcpy(vel.data(), p->v, p->n * sizeof(float4), cudaMemcpyDeviceToHost), "download v");
    ck(cudaMemcpy(mass.data(), p->m, p->n * sizeof(float), cudaMemcpyDeviceToHost), "download m");
    if (p->soa) {
        std::vector<float> x(p->n), y(p->n), z(p->n);
        ck(cudaMemcpy(x.data(), p->x, p->n * sizeof(float), cudaMemcpyDeviceToHost), "download x");
        ck(cudaMemcpy(y.data(), p->y, p->n * sizeof(float), cudaMemcpyDeviceToHost), "download y");
        ck(cudaMemcpy(z.data(), p->z, p->n * sizeof(float), cudaMemcpyDeviceToHost), "download z");
        for (int i = 0; i < p->n; ++i)
            pos[i] = make_float4(x[i], y[i], z[i], 0);
    } else
        ck(cudaMemcpy(pos.data(), p->p, p->n * sizeof(float4), cudaMemcpyDeviceToHost),
           "download p");
    for (int i = 0; i < p->n; ++i)
        s[i] = {{pos[i].x, pos[i].y, pos[i].z}, {vel[i].x, vel[i].y, vel[i].z}, mass[i]};
    return s;
}
std::vector<nbody::Vec3f> Solver::acceleration() const {
    std::vector<float4> a(p->n);
    std::vector<nbody::Vec3f> out(p->n);
    if (p->n)
        ck(cudaMemcpy(a.data(), p->a, p->n * sizeof(float4), cudaMemcpyDeviceToHost), "download a");
    for (int i = 0; i < p->n; ++i)
        out[i] = {a[i].x, a[i].y, a[i].z};
    return out;
}
std::vector<std::string> variants() {
    return {"orig-naive", "orig-tiled", "packed-naive", "branchless", "packed-tiled", "reg2",
            "reg4",       "tile-reg2",  "tile-reg4",    "shuffle",    "soa",          "fused",
            "bh"};
}
std::string hardware() {
    int device = 0;
    ck(cudaGetDevice(&device), "device");
    cudaDeviceProp d{};
    ck(cudaGetDeviceProperties(&d, device), "properties");
    std::ostringstream o;
    o << d.name << "; compute=" << d.major << '.' << d.minor << "; SMs=" << d.multiProcessorCount
      << "; memory=" << d.totalGlobalMem << "; L2=" << d.l2CacheSize;
    return o.str();
}
void profileStart() {
    ck(cudaProfilerStart(), "profiler start");
}
void profileStop() {
    ck(cudaProfilerStop(), "profiler stop");
}
}  // namespace nbody::gpu_detail
