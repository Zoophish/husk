/* Kernel built-ins in standard C++17, for the compiler that builds the
   application. compat/vector_compat.h adds the vector types. */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#include <atomic>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wpass-failed"   /* not every kernel can be vectorised */
#elif defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#ifdef _WIN32
#define __husk_export extern "C" __declspec(dllexport)
#else
#define __husk_export extern "C" __attribute__((visibility("default")))
#endif

/* Gives each program its own copy of every function, so that programs
   linked into one application cannot clash. emit_native.cpp closes it. */
namespace {

#define __global
#define __constant const
#define __local
#define __private
#undef __noinline
#ifdef _MSC_VER
#define __noinline __declspec(noinline)
#else
#define __noinline __attribute__((noinline))
#endif
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
struct half { ushort bits; };
#define M_PI_F 3.14159265358979323846f
#define M_1_PI_F 0.31830988618379067154f

/* ---- Work items ---- */

/* An item in the same row as first. x is its global id in dimension 0. */
struct __husk_work_item {
	const husk::native::Item& first;
	uint x;
	uint get_global_id(uint d) const { return d == 0 ? x : first.global_id[d]; }
	uint get_local_id(uint d) const { return first.local_id[d] + (d == 0 ? x - first.global_id[0] : 0); }
	uint get_group_id(uint d) const { return first.group_id[d]; }
	uint get_local_size(uint d) const { return first.local_size[d]; }
};

/* Items without barriers may run in any order, so the loop over them has
   no dependencies that prevent vectorisation. */
#if defined(__clang__)
#define __HUSK_INDEPENDENT _Pragma("clang loop vectorize(assume_safety)")
#elif defined(_MSC_VER)
#define __HUSK_INDEPENDENT __pragma(loop(ivdep))
#else
#define __HUSK_INDEPENDENT _Pragma("GCC ivdep")
#endif

/* The items of a group share one thread. Other items run during a
   barrier, so barrier() restores the current item. */
static thread_local husk::native::Item* __husk_item;
#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2
inline void barrier(uint)
{
	husk::native::Item* const item = __husk_item;
	item->barrier(item);
	__husk_item = item;
}

/* ---- Scalars ---- */

/* compat/vector_compat.h adds the vector overloads */
using ::sqrt; using ::exp; using ::exp2; using ::log; using ::log2; using ::log10;
using ::sin; using ::cos; using ::tan; using ::asin; using ::acos; using ::atan; using ::atan2;
using ::sinh; using ::cosh; using ::tanh; using ::pow; using ::fmod; using ::fma;
using ::fabs; using ::floor; using ::ceil; using ::trunc; using ::round; using ::copysign;
using ::fmin; using ::fmax; using ::abs; using ::isnan; using ::isinf; using ::isfinite;

inline float min(float a, float b) { return fminf(a, b); }
inline float max(float a, float b) { return fmaxf(a, b); }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline uint min(uint a, uint b) { return a < b ? a : b; }
inline uint max(uint a, uint b) { return a > b ? a : b; }
inline float rsqrt(float x) { return 1.0f / sqrtf(x); }
inline uint clz(uint x)
{
	uint n = 32;
	for (; x; x >>= 1)
		n--;
	return n;
}
inline uint popcount(uint x)
{
	x -= x >> 1 & 0x55555555u;
	x = (x & 0x33333333u) + (x >> 2 & 0x33333333u);
	return ((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u >> 24;
}

template<typename To, typename From>
inline To __husk_bits(From x)
{
	static_assert(sizeof(To) == sizeof(From), "sizes differ");
	To out;
	memcpy(&out, &x, sizeof(out));
	return out;
}
inline float as_float(uint x) { return __husk_bits<float>(x); }
inline float as_float(int x) { return __husk_bits<float>(x); }
inline uint as_uint(float x) { return __husk_bits<uint>(x); }
inline int as_int(float x) { return __husk_bits<int>(x); }

/* Subnormals are converted by scaling, which rounds correctly. */
inline float vload_half(size_t i, const half* p)
{
	const uint h = p[i].bits;
	const uint sign = (h & 0x8000u) << 16;
	const uint magnitude = h & 0x7fffu;
	if (magnitude >= 0x7c00u)   /* infinity and NaN */
		return as_float(sign | 0x7f800000u | (magnitude & 0x3ffu) << 13);
	if (magnitude < 0x400u)     /* zero and subnormals */
		return as_float(sign | as_uint((float)magnitude * 0x1p-24f));
	return as_float(sign | ((magnitude << 13) + 0x38000000u));
}
inline void vstore_half(float x, size_t i, half* p)
{
	const uint bits = as_uint(x);
	const ushort sign = (ushort)(bits >> 16 & 0x8000u);
	const float magnitude = fabsf(x);
	ushort h;
	if (isnan(x))
		h = 0x7e00;
	else if (magnitude >= 65520.0f)
		h = 0x7c00;
	else if (magnitude < 0x1p-14f)
		h = (ushort)lrintf(magnitude * 0x1p24f);
	else {
		/* round to nearest even; a carry increments the exponent */
		const uint m = (bits & 0x7fffffffu) - 0x38000000u;
		h = (ushort)((m + 0xfffu + (m >> 13 & 1u)) >> 13);
	}
	p[i].bits = (ushort)(sign | h);
}

/* ---- Atomics: relaxed, returning the old value ---- */

template<typename T>
inline std::atomic<T>& __husk_atomic(volatile T* p)
{
	static_assert(sizeof(std::atomic<T>) == sizeof(T), "atomics must have the size of the value");
	return *reinterpret_cast<std::atomic<T>*>(const_cast<T*>(p));
}

#define __HUSK_ATOMICS(T) \
	inline T atomic_add(volatile T* p, T v) \
	{ return __husk_atomic(p).fetch_add(v, std::memory_order_relaxed); } \
	inline T atomic_inc(volatile T* p) { return atomic_add(p, (T)1); } \
	inline T atomic_or(volatile T* p, T v) \
	{ return __husk_atomic(p).fetch_or(v, std::memory_order_relaxed); } \
	inline T atomic_and(volatile T* p, T v) \
	{ return __husk_atomic(p).fetch_and(v, std::memory_order_relaxed); } \
	inline T atomic_xchg(volatile T* p, T v) \
	{ return __husk_atomic(p).exchange(v, std::memory_order_relaxed); } \
	inline T atomic_cmpxchg(volatile T* p, T expected, T v) \
	{ \
		__husk_atomic(p).compare_exchange_strong(expected, v, std::memory_order_relaxed); \
		return expected; \
	} \
	inline T atomic_min(volatile T* p, T v) \
	{ \
		T old = __husk_atomic(p).load(std::memory_order_relaxed); \
		while (v < old && !__husk_atomic(p).compare_exchange_weak(old, v, std::memory_order_relaxed)) {} \
		return old; \
	} \
	inline T atomic_max(volatile T* p, T v) \
	{ \
		T old = __husk_atomic(p).load(std::memory_order_relaxed); \
		while (v > old && !__husk_atomic(p).compare_exchange_weak(old, v, std::memory_order_relaxed)) {} \
		return old; \
	}
__HUSK_ATOMICS(int)
__HUSK_ATOMICS(uint)
#undef __HUSK_ATOMICS
