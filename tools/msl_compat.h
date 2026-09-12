#include <metal_stdlib>
using namespace metal;
#define HUSK_KERNEL 1
#define __kernel kernel
#define __global device
#define __constant constant
#define __local threadgroup
#define __private thread
#define __noinline __attribute__((noinline))
#define get_global_id(d) (__gid[d] + __params.__gwo[d])
#define get_local_id(d) __lid[d]
#define get_group_id(d) __wgid[d]
#define get_local_size(d) __tpg[d]
#define CLK_LOCAL_MEM_FENCE mem_flags::mem_threadgroup
#define CLK_GLOBAL_MEM_FENCE mem_flags::mem_device
#define barrier threadgroup_barrier
inline uint atomic_inc(volatile threadgroup uint* p)
{ return atomic_fetch_add_explicit((volatile threadgroup atomic_uint*)p, 1u, memory_order_relaxed); }
inline uint atomic_inc(volatile device uint* p)
{ return atomic_fetch_add_explicit((volatile device atomic_uint*)p, 1u, memory_order_relaxed); }
inline int atomic_inc(volatile threadgroup int* p)
{ return atomic_fetch_add_explicit((volatile threadgroup atomic_int*)p, 1, memory_order_relaxed); }
inline int atomic_inc(volatile device int* p)
{ return atomic_fetch_add_explicit((volatile device atomic_int*)p, 1, memory_order_relaxed); }
inline uint atomic_add(volatile threadgroup uint* p, uint v)
{ return atomic_fetch_add_explicit((volatile threadgroup atomic_uint*)p, v, memory_order_relaxed); }
inline uint atomic_add(volatile device uint* p, uint v)
{ return atomic_fetch_add_explicit((volatile device atomic_uint*)p, v, memory_order_relaxed); }
inline int atomic_add(volatile device int* p, int v)
{ return atomic_fetch_add_explicit((volatile device atomic_int*)p, v, memory_order_relaxed); }
inline uint atomic_or(volatile device uint* p, uint v)
{ return atomic_fetch_or_explicit((volatile device atomic_uint*)p, v, memory_order_relaxed); }
inline uint atomic_min(volatile device uint* p, uint v)
{ return atomic_fetch_min_explicit((volatile device atomic_uint*)p, v, memory_order_relaxed); }
inline int atomic_min(volatile device int* p, int v)
{ return atomic_fetch_min_explicit((volatile device atomic_int*)p, v, memory_order_relaxed); }
inline uint atomic_or(volatile threadgroup uint* p, uint v)
{ return atomic_fetch_or_explicit((volatile threadgroup atomic_uint*)p, v, memory_order_relaxed); }
#define HUSK_HAVE_SUB_GROUPS 1
inline uint sub_group_reduce_add(uint v) { return simd_sum(v); }
inline float vload_half(size_t i, const device half* p) { return (float)p[i]; }
inline void vstore_half(float v, size_t i, device half* p) { p[i] = (half)v; }
inline float as_float(uint x) { return as_type<float>(x); }
inline float as_float(int x) { return as_type<float>(x); }
inline uint as_uint(float x) { return as_type<uint>(x); }
inline int as_int(float x) { return as_type<int>(x); }
#ifndef HUSK_PROF
#define HUSK_PROF 0
#define HUSK_PROF_ADD(zone, count)
#endif
