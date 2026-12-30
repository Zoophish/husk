/* Kernel built-ins that Metal lacks or names differently. */
#include <metal_stdlib>
using namespace metal;
#define __global device
#define __constant constant
#define __local threadgroup
#define __private thread
#define __noinline __attribute__((noinline))
#define CLK_LOCAL_MEM_FENCE mem_flags::mem_threadgroup
#define CLK_GLOBAL_MEM_FENCE mem_flags::mem_device
#define barrier threadgroup_barrier

/* The current work item. */
struct __husk_work_item {
	uint3 global_id, local_id, group_id, local_size;
	uint get_global_id(uint d) const { return global_id[d]; }
	uint get_local_id(uint d) const { return local_id[d]; }
	uint get_group_id(uint d) const { return group_id[d]; }
	uint get_local_size(uint d) const { return local_size[d]; }
};

/* Atomics: relaxed, returning the old value. */
#define __HUSK_DEFINE_ATOMICS(space, T, A) \
inline T atomic_add(volatile space T* p, T v) \
{ return atomic_fetch_add_explicit((volatile space A*)p, v, memory_order_relaxed); } \
inline T atomic_inc(volatile space T* p) { return atomic_add(p, T(1)); } \
inline T atomic_min(volatile space T* p, T v) \
{ return atomic_fetch_min_explicit((volatile space A*)p, v, memory_order_relaxed); } \
inline T atomic_max(volatile space T* p, T v) \
{ return atomic_fetch_max_explicit((volatile space A*)p, v, memory_order_relaxed); } \
inline T atomic_or(volatile space T* p, T v) \
{ return atomic_fetch_or_explicit((volatile space A*)p, v, memory_order_relaxed); } \
inline T atomic_and(volatile space T* p, T v) \
{ return atomic_fetch_and_explicit((volatile space A*)p, v, memory_order_relaxed); } \
inline T atomic_xchg(volatile space T* p, T v) \
{ return atomic_exchange_explicit((volatile space A*)p, v, memory_order_relaxed); } \
/* the weak exchange may fail even if the value matches, so retry */ \
inline T atomic_cmpxchg(volatile space T* p, T expected, T v) \
{ \
	T found = expected; \
	while (!atomic_compare_exchange_weak_explicit((volatile space A*)p, &found, v, \
	                                              memory_order_relaxed, memory_order_relaxed) \
	       && found == expected) {} \
	return found; \
}
__HUSK_DEFINE_ATOMICS(device, uint, atomic_uint)
__HUSK_DEFINE_ATOMICS(device, int, atomic_int)
__HUSK_DEFINE_ATOMICS(threadgroup, uint, atomic_uint)
__HUSK_DEFINE_ATOMICS(threadgroup, int, atomic_int)
#undef __HUSK_DEFINE_ATOMICS

inline uint sub_group_reduce_add(uint v) { return simd_sum(v); }
inline float vload_half(size_t i, const device half* p) { return (float)p[i]; }
inline float vload_half(size_t i, const constant half* p) { return (float)p[i]; }
inline void vstore_half(float v, size_t i, device half* p) { p[i] = (half)v; }
inline float as_float(uint x) { return as_type<float>(x); }
inline float as_float(int x) { return as_type<float>(x); }
inline uint as_uint(float x) { return as_type<uint>(x); }
inline int as_int(float x) { return as_type<int>(x); }
