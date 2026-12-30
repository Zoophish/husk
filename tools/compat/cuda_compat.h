/* Kernel built-ins for CUDA. */
#define __global
#define __constant const
#define __local
#define __private
#define __noinline __noinline__
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
typedef unsigned short half;
#define M_PI_F 3.14159265358979323846f
#define M_1_PI_F 0.31830988618379067154f
#ifndef INT_MAX
#define INT_MAX 2147483647
#endif
#ifndef UINT_MAX
#define UINT_MAX 4294967295u
#endif
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38f
#endif
#ifndef FLT_EPSILON
#define FLT_EPSILON 1.192092896e-07f
#endif
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

inline uint __husk_component(const uint3 v, uint d) { return d == 0 ? v.x : d == 1 ? v.y : v.z; }
inline uint __husk_component(const dim3 v, uint d) { return d == 0 ? v.x : d == 1 ? v.y : v.z; }
inline uint get_local_id(uint d) { return __husk_component(threadIdx, d); }
inline uint get_group_id(uint d) { return __husk_component(blockIdx, d); }
inline uint get_local_size(uint d) { return __husk_component(blockDim, d); }
/* The global work offset an entry is launched with. */
struct __husk_work_item {
	uint offset[4];
	uint get_global_id(uint d) const
	{ return get_group_id(d) * get_local_size(d) + get_local_id(d) + offset[d]; }
};
#define CLK_LOCAL_MEM_FENCE 0
#define CLK_GLOBAL_MEM_FENCE 0
#define barrier(flags) __syncthreads()

inline float vload_half(size_t i, const half* p)
{ float f; ushort h = p[i]; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
inline void vstore_half(float v, size_t i, half* p)
{ ushort h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v)); p[i] = h; }
inline float as_float(uint x) { return __uint_as_float(x); }
inline float as_float(int x) { return __int_as_float(x); }
inline uint as_uint(float x) { return __float_as_uint(x); }
inline int as_int(float x) { return __float_as_int(x); }
/* relaxed ordering; volatile parameters accept plain pointers */
inline uint atomic_inc(volatile uint* p) { return atomicAdd((uint*)p, 1u); }
inline int atomic_inc(volatile int* p) { return atomicAdd((int*)p, 1); }
inline uint atomic_add(volatile uint* p, uint v) { return atomicAdd((uint*)p, v); }
inline int atomic_add(volatile int* p, int v) { return atomicAdd((int*)p, v); }
inline uint atomic_or(volatile uint* p, uint v) { return atomicOr((uint*)p, v); }
inline int atomic_or(volatile int* p, int v) { return atomicOr((int*)p, v); }
inline uint atomic_and(volatile uint* p, uint v) { return atomicAnd((uint*)p, v); }
inline int atomic_and(volatile int* p, int v) { return atomicAnd((int*)p, v); }
inline uint atomic_min(volatile uint* p, uint v) { return atomicMin((uint*)p, v); }
inline int atomic_min(volatile int* p, int v) { return atomicMin((int*)p, v); }
inline uint atomic_max(volatile uint* p, uint v) { return atomicMax((uint*)p, v); }
inline int atomic_max(volatile int* p, int v) { return atomicMax((int*)p, v); }
inline uint atomic_xchg(volatile uint* p, uint v) { return atomicExch((uint*)p, v); }
inline int atomic_xchg(volatile int* p, int v) { return atomicExch((int*)p, v); }
inline uint atomic_cmpxchg(volatile uint* p, uint expected, uint v)
{ return atomicCAS((uint*)p, expected, v); }
inline int atomic_cmpxchg(volatile int* p, int expected, int v)
{ return atomicCAS((int*)p, expected, v); }
inline uint clz(uint x) { return (uint)__clz((int)x); }
inline uint popcount(uint x) { return (uint)__popc(x); }
inline uint sub_group_reduce_add(uint v)
{
	const unsigned mask = __activemask();
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
	return v;
}
