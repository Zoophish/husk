/* Declares the built-in types, macros and functions of kernels. The
   kernel tool includes this file ahead of each source. Every target
   implements the same set, natively or in its compatibility header. */


#define HUSK_KERNEL 1

#define __kernel __attribute__((annotate("husk.kernel"))) kernel
/* A kernel that traces rays through the rt extension. CUDA emits it as
   an OptiX raygen program. Other targets treat it as __kernel. */
#define __kernel_rt __attribute__((annotate("husk.kernel_rt"))) kernel
#define __noinline __attribute__((noinline))

/* Clang gives temporaries and member function objects the generic
   address space, which a __private pointer or reference cannot bind to.
   This definition makes __private mean generic for Clang; check.cpp
   enforces the qualifiers as written. It is an empty attribute because
   declarations must still begin at the qualifier. */
#define __private __attribute__(())

/* ---- Types ---- */

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
typedef __SIZE_TYPE__ size_t;

/* vectors of 2, 3 and 4 components; 3-component vectors have the size
   and alignment of 4 */
#define HUSK_VECTORS(T) \
	typedef T T##2 __attribute__((ext_vector_type(2))); \
	typedef T T##3 __attribute__((ext_vector_type(3))); \
	typedef T T##4 __attribute__((ext_vector_type(4)));
HUSK_VECTORS(float)
HUSK_VECTORS(int)
HUSK_VECTORS(uint)
#undef HUSK_VECTORS

#define float2(...) ((float2)(__VA_ARGS__))
#define float3(...) ((float3)(__VA_ARGS__))
#define float4(...) ((float4)(__VA_ARGS__))
#define int2(...) ((int2)(__VA_ARGS__))
#define int3(...) ((int3)(__VA_ARGS__))
#define int4(...) ((int4)(__VA_ARGS__))
#define uint2(...) ((uint2)(__VA_ARGS__))
#define uint3(...) ((uint3)(__VA_ARGS__))
#define uint4(...) ((uint4)(__VA_ARGS__))

/* ---- Constants ---- */

#define M_PI_F 3.14159265358979323846f
#define M_1_PI_F 0.31830988618379067154f
#define INT_MAX 2147483647
#define UINT_MAX 4294967295u
#define FLT_MAX 3.402823466e+38f
#define FLT_EPSILON 1.192092896e-07f
#define INFINITY __builtin_inff()

/* ---- Work items: in kernels only ---- */

uint get_global_id(uint dimension);
uint get_local_id(uint dimension);
uint get_group_id(uint dimension);
uint get_local_size(uint dimension);

#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2
void barrier(uint flags);

/* ---- Functions of floats, by component ---- */

#define HUSK_EACH_FLOAT(X) X(float) X(float2) X(float3) X(float4)
#define HUSK_DECLARE(T) \
	T sqrt(T x); T rsqrt(T x); T exp(T x); T exp2(T x); T log(T x); T log2(T x); T log10(T x); \
	T sin(T x); T cos(T x); T tan(T x); T asin(T x); T acos(T x); T atan(T x); \
	T sinh(T x); T cosh(T x); T tanh(T x); \
	T fabs(T x); T floor(T x); T ceil(T x); T trunc(T x); T round(T x); T fract(T x); T sign(T x); \
	T pow(T x, T y); T fmod(T x, T y); T atan2(T y, T x); T copysign(T x, T y); T step(T edge, T x); \
	T fmin(T x, T y); T fmax(T x, T y); T min(T x, T y); T max(T x, T y); \
	T fma(T a, T b, T c); T clamp(T x, T lo, T hi); T mix(T a, T b, T t); \
	T smoothstep(T lo, T hi, T x);
HUSK_EACH_FLOAT(HUSK_DECLARE)
#undef HUSK_DECLARE

/* overloads that take a scalar with vectors */
#define HUSK_DECLARE(T) \
	T min(T x, float y); T max(T x, float y); T fmin(T x, float y); T fmax(T x, float y); \
	T clamp(T x, float lo, float hi); T mix(T a, T b, float t); T pow(T x, float y); \
	float dot(T a, T b); float length(T v); float distance(T a, T b); T normalize(T v);
HUSK_DECLARE(float2) HUSK_DECLARE(float3) HUSK_DECLARE(float4)
#undef HUSK_DECLARE
#undef HUSK_EACH_FLOAT

float3 cross(float3 a, float3 b);
bool isnan(float x);
bool isinf(float x);
bool isfinite(float x);

/* ---- Functions of integers ---- */

#define HUSK_DECLARE(T) T min(T a, T b); T max(T a, T b); T clamp(T x, T lo, T hi);
HUSK_DECLARE(int) HUSK_DECLARE(int2) HUSK_DECLARE(int3) HUSK_DECLARE(int4)
HUSK_DECLARE(uint) HUSK_DECLARE(uint2) HUSK_DECLARE(uint3) HUSK_DECLARE(uint4)
#undef HUSK_DECLARE

int abs(int x);
uint clz(uint x);
uint popcount(uint x);

/* ---- Conversions ---- */

float as_float(uint x);
float as_float(int x);
uint as_uint(float x);
int as_int(float x);

#define HUSK_DECLARE(space) \
	float vload_half(size_t index, space const half* p);
HUSK_DECLARE(__global) HUSK_DECLARE(__constant)
#undef HUSK_DECLARE
void vstore_half(float x, size_t index, __global half* p);

/* ---- Atomics: relaxed, returning the old value ---- */

#define HUSK_DECLARE(space, T) \
	T atomic_inc(volatile space T* p); \
	T atomic_add(volatile space T* p, T x); \
	T atomic_min(volatile space T* p, T x); \
	T atomic_max(volatile space T* p, T x); \
	T atomic_or(volatile space T* p, T x); \
	T atomic_and(volatile space T* p, T x); \
	T atomic_xchg(volatile space T* p, T x); \
	T atomic_cmpxchg(volatile space T* p, T expected, T x);
HUSK_DECLARE(__global, uint) HUSK_DECLARE(__global, int)
HUSK_DECLARE(__local, uint) HUSK_DECLARE(__local, int)
#undef HUSK_DECLARE

/* ---- Sub-groups: where the target has them ---- */

#ifdef HUSK_HAVE_SUB_GROUPS
uint sub_group_reduce_add(uint x);
#endif

/* ---- Profiling ---- */

#ifndef HUSK_PROF
#define HUSK_PROF 0
#endif
#define HUSK_PROF_ADD(zone, count) ((void)(zone), (void)(count))
