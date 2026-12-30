/* The parts of the CUDA toolkit that translations use, so that Clang can
   check them without the toolkit. NVRTC treats every function as a
   device function by default. The pragma has the same effect. */
#pragma clang force_cuda_host_device begin

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __align__(n) __attribute__((aligned(n)))

typedef __SIZE_TYPE__ size_t;
struct uint3 { unsigned x, y, z; };
struct __attribute__((aligned(8))) uint2 { unsigned x, y; };
struct __attribute__((aligned(8))) float2 { float x, y; };
struct float3 { float x, y, z; };
struct __attribute__((aligned(16))) float4 { float x, y, z, w; };
struct __attribute__((aligned(16))) uint4 { unsigned x, y, z, w; };
uint2 make_uint2(unsigned x, unsigned y);
uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w);
uint3 make_uint3(unsigned x, unsigned y, unsigned z);
float2 make_float2(float x, float y);
float3 make_float3(float x, float y, float z);
float4 make_float4(float x, float y, float z, float w);
struct dim3 { unsigned x, y, z; };
extern __device__ const uint3 blockIdx, threadIdx;
extern __device__ const dim3 blockDim;
unsigned __activemask();
unsigned __shfl_xor_sync(unsigned mask, unsigned v, int offset);

float __uint_as_float(unsigned x);
float __int_as_float(int x);
unsigned __float_as_uint(float x);
int __float_as_int(float x);
int __clz(int x);
int __popc(unsigned x);

#define SHIM_ATOMIC(name) int name(int* p, int v); unsigned name(unsigned* p, unsigned v);
SHIM_ATOMIC(atomicAdd) SHIM_ATOMIC(atomicOr) SHIM_ATOMIC(atomicAnd)
SHIM_ATOMIC(atomicMin) SHIM_ATOMIC(atomicMax) SHIM_ATOMIC(atomicExch)
int atomicCAS(int* p, int expected, int v);
unsigned atomicCAS(unsigned* p, unsigned expected, unsigned v);

#define SHIM_UNARY(name) float name(float x);
SHIM_UNARY(sqrtf) SHIM_UNARY(floorf) SHIM_UNARY(sqrt) SHIM_UNARY(rsqrt)
SHIM_UNARY(exp) SHIM_UNARY(exp2) SHIM_UNARY(log) SHIM_UNARY(log2) SHIM_UNARY(log10)
SHIM_UNARY(sin) SHIM_UNARY(cos) SHIM_UNARY(tan) SHIM_UNARY(asin) SHIM_UNARY(acos) SHIM_UNARY(atan)
SHIM_UNARY(sinh) SHIM_UNARY(cosh) SHIM_UNARY(tanh)
SHIM_UNARY(fabs) SHIM_UNARY(floor) SHIM_UNARY(ceil) SHIM_UNARY(trunc) SHIM_UNARY(round)
#define SHIM_BINARY(name) float name(float x, float y);
SHIM_BINARY(fminf) SHIM_BINARY(fmaxf) SHIM_BINARY(fmin) SHIM_BINARY(fmax)
SHIM_BINARY(min) SHIM_BINARY(max) SHIM_BINARY(pow) SHIM_BINARY(fmod)
SHIM_BINARY(atan2) SHIM_BINARY(copysign)
int min(int a, int b);
int max(int a, int b);
unsigned min(unsigned a, unsigned b);
unsigned max(unsigned a, unsigned b);
float __fdividef(float a, float b);
float fma(float a, float b, float c);
int abs(int x);
bool isnan(float x);
bool isinf(float x);
bool isfinite(float x);
