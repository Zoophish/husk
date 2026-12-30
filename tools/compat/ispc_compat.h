/* Kernel built-ins for ISPC. Buffers are uniform: every item sees the
   same memory. Values are varying: each item has its own. */
#define __global uniform
#define __constant const uniform
#define __private
#define __noinline noinline
#define ushort uint16
#define uchar uint8
#define ulong uint64
#define half uint16
#define volatile
#define M_PI_F 3.14159265358979323846f
#define M_1_PI_F 0.31830988618379067154f
#define INT_MAX 2147483647
#define UINT_MAX 4294967295u
#define FLT_EPSILON 1.192092896e-07f
#define INFINITY floatbits(0x7f800000u)

/* ---- Work items ---- */

/* matches the start of husk::native::Item */
struct __husk_item {
	uint32 global_id[3], local_id[3], group_id[3], local_size[3];
};
#define get_global_id(d) ((d) == 0 ? __x : __first->global_id[d])
#define get_local_id(d) (__first->local_id[d] + ((d) == 0 ? __x - __first->global_id[0] : 0u))
#define get_group_id(d) (__first->group_id[d])
#define get_local_size(d) (__first->local_size[d])

/* ---- Vectors ---- */

#define __HUSK_VECTORS(T) \
	typedef T<2> T##2; \
	typedef T<3> T##3; \
	typedef T<4> T##4; \
	static inline T##2 __husk_##T##2(T s) { T##2 r = { s, s }; return r; } \
	static inline T##2 __husk_##T##2(T x, T y) { T##2 r = { x, y }; return r; } \
	static inline T##3 __husk_##T##3(T s) { T##3 r = { s, s, s }; return r; } \
	static inline T##3 __husk_##T##3(T x, T y, T z) { T##3 r = { x, y, z }; return r; } \
	static inline T##3 __husk_##T##3(T##2 v, T z) { T##3 r = { v.x, v.y, z }; return r; } \
	static inline T##3 __husk_##T##3(T x, T##2 v) { T##3 r = { x, v.x, v.y }; return r; } \
	static inline T##4 __husk_##T##4(T s) { T##4 r = { s, s, s, s }; return r; } \
	static inline T##4 __husk_##T##4(T x, T y, T z, T w) { T##4 r = { x, y, z, w }; return r; } \
	static inline T##4 __husk_##T##4(T##3 v, T w) { T##4 r = { v.x, v.y, v.z, w }; return r; } \
	static inline T##4 __husk_##T##4(T x, T##3 v) { T##4 r = { x, v.x, v.y, v.z }; return r; } \
	static inline T##4 __husk_##T##4(T##2 v, T z, T w) { T##4 r = { v.x, v.y, z, w }; return r; } \
	static inline T##4 __husk_##T##4(T##2 a, T##2 b) { T##4 r = { a.x, a.y, b.x, b.y }; return r; } \
	static inline void __husk_set_xy(T##3& v, T##2 a) { v.x = a.x; v.y = a.y; } \
	static inline void __husk_set_yz(T##3& v, T##2 a) { v.y = a.x; v.z = a.y; } \
	static inline void __husk_set_xz(T##3& v, T##2 a) { v.x = a.x; v.z = a.y; } \
	static inline void __husk_set_xy(T##4& v, T##2 a) { v.x = a.x; v.y = a.y; } \
	static inline void __husk_set_yz(T##4& v, T##2 a) { v.y = a.x; v.z = a.y; } \
	static inline void __husk_set_xz(T##4& v, T##2 a) { v.x = a.x; v.z = a.y; } \
	static inline void __husk_set_zw(T##4& v, T##2 a) { v.z = a.x; v.w = a.y; } \
	static inline void __husk_set_xyz(T##4& v, T##3 a) { v.x = a.x; v.y = a.y; v.z = a.z; } \
	static inline void __husk_set_yzw(T##4& v, T##3 a) { v.y = a.x; v.z = a.y; v.w = a.z; }
__HUSK_VECTORS(float)
__HUSK_VECTORS(int)
__HUSK_VECTORS(uint)

#define float2(...) __husk_float2(__VA_ARGS__)
#define float3(...) __husk_float3(__VA_ARGS__)
#define float4(...) __husk_float4(__VA_ARGS__)
#define int2(...) __husk_int2(__VA_ARGS__)
#define int3(...) __husk_int3(__VA_ARGS__)
#define int4(...) __husk_int4(__VA_ARGS__)
#define uint2(...) __husk_uint2(__VA_ARGS__)
#define uint3(...) __husk_uint3(__VA_ARGS__)
#define uint4(...) __husk_uint4(__VA_ARGS__)

/* ---- Functions that ISPC lacks or defines with less precision ---- */

static inline float __husk_rsqrt(float x) { return 1.0f / sqrt(x); }
static inline float __husk_fract(float x) { return min(x - floor(x), 0.99999994f); }
static inline float __husk_sign(float x) { return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f; }
static inline float __husk_exp2(float x) { return exp(x * 0.693147180559945309417f); }
static inline float __husk_log2(float x) { return log(x) * 1.44269504088896340736f; }
static inline float __husk_log10(float x) { return log(x) * 0.434294481903251827651f; }
/* the series near zero, where the exponentials cancel */
static inline float __husk_sinh(float x)
{ const float e = exp(x), y = x * x; return abs(x) < 0.5f ? x * (1.0f + y * (0.16666667f + y * (0.0083333333f + y * 0.00019841270f))) : 0.5f * (e - 1.0f / e); }
static inline float __husk_cosh(float x) { const float e = exp(x); return 0.5f * (e + 1.0f / e); }
static inline float __husk_tanh(float x) { return __husk_sinh(x) / __husk_cosh(x); }
static inline float __husk_fmod(float x, float y) { return x - y * trunc(x / y); }
static inline float __husk_copysign(float x, float y)
{ return floatbits((intbits(x) & 0x7fffffffu) | (intbits(y) & 0x80000000u)); }
static inline float __husk_step(float edge, float x) { return x < edge ? 0.0f : 1.0f; }
static inline float __husk_round(float x) { return x < 0.0f ? -floor(0.5f - x) : floor(x + 0.5f); }

/* name(x) as f(x) for scalars and for each component of a vector */
#define __HUSK_UNARY_VECTORS(name, f) \
	static inline float2 name(float2 v) { float2 r = { f(v.x), f(v.y) }; return r; } \
	static inline float3 name(float3 v) { float3 r = { f(v.x), f(v.y), f(v.z) }; return r; } \
	static inline float4 name(float4 v) { float4 r = { f(v.x), f(v.y), f(v.z), f(v.w) }; return r; }
#define __HUSK_UNARY(name, f) \
	static inline float name(float x) { return f(x); } \
	__HUSK_UNARY_VECTORS(name, f)
#define __HUSK_BINARY_VECTORS(T, name, f) \
	static inline T##2 name(T##2 a, T##2 b) { T##2 r = { f(a.x, b.x), f(a.y, b.y) }; return r; } \
	static inline T##3 name(T##3 a, T##3 b) \
	{ T##3 r = { f(a.x, b.x), f(a.y, b.y), f(a.z, b.z) }; return r; } \
	static inline T##4 name(T##4 a, T##4 b) \
	{ T##4 r = { f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), f(a.w, b.w) }; return r; }
#define __HUSK_BINARY(T, name, f) \
	static inline T name(T a, T b) { return f(a, b); } \
	__HUSK_BINARY_VECTORS(T, name, f)
/* with a scalar for the second argument of a vector */
#define __HUSK_BINARY_SCALAR(name, f) \
	static inline float2 name(float2 a, float b) { float2 r = { f(a.x, b), f(a.y, b) }; return r; } \
	static inline float3 name(float3 a, float b) { float3 r = { f(a.x, b), f(a.y, b), f(a.z, b) }; return r; } \
	static inline float4 name(float4 a, float b) \
	{ float4 r = { f(a.x, b), f(a.y, b), f(a.z, b), f(a.w, b) }; return r; }

/* Names that ISPC defines for scalars get a macro, so that kernels use
   the versions here. */
__HUSK_UNARY(__husk_v_sqrt, sqrt)
__HUSK_UNARY(__husk_v_exp, exp)
__HUSK_UNARY(__husk_v_log, log)
__HUSK_UNARY(__husk_v_sin, sin)
__HUSK_UNARY(__husk_v_cos, cos)
__HUSK_UNARY(__husk_v_tan, tan)
__HUSK_UNARY(__husk_v_asin, asin)
__HUSK_UNARY(__husk_v_acos, acos)
__HUSK_UNARY(__husk_v_atan, atan)
__HUSK_UNARY(__husk_v_fabs, abs)
__HUSK_UNARY(__husk_v_floor, floor)
__HUSK_UNARY(__husk_v_ceil, ceil)
__HUSK_UNARY(__husk_v_trunc, trunc)
__HUSK_UNARY(__husk_v_rsqrt, __husk_rsqrt)
__HUSK_UNARY(__husk_v_round, __husk_round)
__HUSK_BINARY(float, __husk_v_min, min) __HUSK_BINARY_SCALAR(__husk_v_min, min)
__HUSK_BINARY(float, __husk_v_max, max) __HUSK_BINARY_SCALAR(__husk_v_max, max)
__HUSK_BINARY(int, __husk_v_min, min) __HUSK_BINARY(int, __husk_v_max, max)
__HUSK_BINARY(uint, __husk_v_min, min) __HUSK_BINARY(uint, __husk_v_max, max)
__HUSK_BINARY(float, __husk_v_pow, pow) __HUSK_BINARY_SCALAR(__husk_v_pow, pow)
__HUSK_BINARY(float, __husk_v_atan2, atan2)
#define sqrt __husk_v_sqrt
#define rsqrt __husk_v_rsqrt
#define exp __husk_v_exp
#define log __husk_v_log
#define sin __husk_v_sin
#define cos __husk_v_cos
#define tan __husk_v_tan
#define asin __husk_v_asin
#define acos __husk_v_acos
#define atan __husk_v_atan
#define atan2 __husk_v_atan2
#define fabs __husk_v_fabs
#define floor __husk_v_floor
#define ceil __husk_v_ceil
#define trunc __husk_v_trunc
#define round __husk_v_round
#define pow __husk_v_pow
#define min __husk_v_min
#define max __husk_v_max
#define fmin __husk_v_min
#define fmax __husk_v_max
#define clamp __husk_clamp

__HUSK_UNARY(exp2, __husk_exp2)
__HUSK_UNARY(log2, __husk_log2)
__HUSK_UNARY(log10, __husk_log10)
__HUSK_UNARY(sinh, __husk_sinh)
__HUSK_UNARY(cosh, __husk_cosh)
__HUSK_UNARY(tanh, __husk_tanh)
__HUSK_UNARY(fract, __husk_fract)
__HUSK_UNARY(sign, __husk_sign)
__HUSK_BINARY(float, fmod, __husk_fmod)
__HUSK_BINARY(float, copysign, __husk_copysign)
__HUSK_BINARY(float, step, __husk_step)

static inline float fma(float a, float b, float c) { return (float)((double)a * b + c); }
static inline float2 fma(float2 a, float2 b, float2 c)
{ float2 r = { fma(a.x, b.x, c.x), fma(a.y, b.y, c.y) }; return r; }
static inline float3 fma(float3 a, float3 b, float3 c)
{ float3 r = { fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z) }; return r; }
static inline float4 fma(float4 a, float4 b, float4 c)
{ float4 r = { fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z), fma(a.w, b.w, c.w) }; return r; }

#define __HUSK_CLAMP(T) static inline T __husk_clamp(T x, T lo, T hi) { return min(max(x, lo), hi); }
__HUSK_CLAMP(float) __HUSK_CLAMP(float2) __HUSK_CLAMP(float3) __HUSK_CLAMP(float4)
__HUSK_CLAMP(int) __HUSK_CLAMP(int2) __HUSK_CLAMP(int3) __HUSK_CLAMP(int4)
__HUSK_CLAMP(uint) __HUSK_CLAMP(uint2) __HUSK_CLAMP(uint3) __HUSK_CLAMP(uint4)

static inline float mix(float a, float b, float t) { return a + (b - a) * t; }
static inline float smoothstep(float lo, float hi, float x)
{ const float t = clamp((x - lo) / (hi - lo), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }
#define __HUSK_VECTOR_ONLY(V) \
	static inline V __husk_clamp(V x, float lo, float hi) { return min(max(x, lo), hi); } \
	static inline V mix(V a, V b, V t) { return a + (b - a) * t; } \
	static inline V mix(V a, V b, float t) { return a + (b - a) * t; } \
	static inline V smoothstep(V lo, V hi, V x) \
	{ const V t = clamp((x - lo) / (hi - lo), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }
__HUSK_VECTOR_ONLY(float2) __HUSK_VECTOR_ONLY(float3) __HUSK_VECTOR_ONLY(float4)

/* ---- Geometry ---- */

static inline float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
static inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline float3 cross(float3 a, float3 b)
{ float3 r = { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; return r; }
#define __HUSK_GEOMETRIC(V) \
	static inline float length(V v) { return sqrt(dot(v, v)); } \
	static inline float distance(V a, V b) { return length(a - b); } \
	static inline V normalize(V v) { return v * rsqrt(dot(v, v)); }
__HUSK_GEOMETRIC(float2) __HUSK_GEOMETRIC(float3) __HUSK_GEOMETRIC(float4)

/* ---- Bits and conversions ---- */

static inline bool isinf(float x) { return (intbits(x) & 0x7fffffffu) == 0x7f800000u; }
static inline bool isfinite(float x) { return (intbits(x) & 0x7f800000u) != 0x7f800000u; }
static inline uint clz(uint x) { return x == 0u ? 32u : (uint)count_leading_zeros(x); }
static inline uint popcount(uint x) { return (uint)popcnt((int)x); }
static inline float as_float(uint x) { return floatbits(x); }
static inline float as_float(int x) { return floatbits(x); }
static inline uint as_uint(float x) { return (uint)intbits(x); }
static inline int as_int(float x) { return (int)intbits(x); }
static inline float vload_half(size_t i, uniform const uint16* p) { return half_to_float(p[i]); }
static inline void vstore_half(float x, size_t i, uniform uint16* p) { p[i] = (uint16)float_to_half(x); }

/* ---- Atomics: returning the old value ---- */

#define __HUSK_ATOMICS(T) \
	static inline T atomic_add(uniform T* p, T v) { return atomic_add_global(p, v); } \
	static inline T atomic_inc(uniform T* p) { return atomic_add_global(p, (T)1); } \
	static inline T atomic_min(uniform T* p, T v) { return atomic_min_global(p, v); } \
	static inline T atomic_max(uniform T* p, T v) { return atomic_max_global(p, v); } \
	static inline T atomic_or(uniform T* p, T v) { return atomic_or_global(p, v); } \
	static inline T atomic_and(uniform T* p, T v) { return atomic_and_global(p, v); } \
	static inline T atomic_xchg(uniform T* p, T v) { return atomic_swap_global(p, v); } \
	static inline T atomic_cmpxchg(uniform T* p, T expected, T v) \
	{ return atomic_compare_exchange_global(p, expected, v); }
__HUSK_ATOMICS(int32)
__HUSK_ATOMICS(uint32)
