/* Vector types and functions for CUDA and native C++, which lack
   them. Sizes and alignments match Metal's. The kernel
   tool turns swizzles into accessors: v.xy becomes v._xy() when read
   and v._set_xy() when assigned. */

template<typename V, typename T>
struct __husk_ref2 {
	T& a;
	T& b;
	operator V() const { return V(a, b); }
	void operator=(const V& v) const { a = v.x; b = v.y; }
	void operator+=(const V& v) const { *this = V(*this) + v; }
	void operator-=(const V& v) const { *this = V(*this) - v; }
	void operator*=(const V& v) const { *this = V(*this) * v; }
	void operator/=(const V& v) const { *this = V(*this) / v; }
};
template<typename V, typename T>
struct __husk_ref3 {
	T& a;
	T& b;
	T& c;
	operator V() const { return V(a, b, c); }
	void operator=(const V& v) const { a = v.x; b = v.y; c = v.z; }
	void operator+=(const V& v) const { *this = V(*this) + v; }
	void operator-=(const V& v) const { *this = V(*this) - v; }
	void operator*=(const V& v) const { *this = V(*this) * v; }
	void operator/=(const V& v) const { *this = V(*this) / v; }
};

#define __HUSK_DEFINE_VECTORS(T, T2, T3, T4) \
struct alignas(2 * sizeof(T)) T2 { \
	T x, y; \
	T2() = default; \
	constexpr T2(T s) : x(s), y(s) {} \
	constexpr T2(T a, T b) : x(a), y(b) {} \
	T2 _xy() const { return *this; } \
	__husk_ref2<T2, T> _set_xy() { return { x, y }; } \
}; \
struct alignas(4 * sizeof(T)) T3 { \
	T x, y, z; \
	T3() = default; \
	constexpr T3(T s) : x(s), y(s), z(s) {} \
	constexpr T3(T a, T b, T c) : x(a), y(b), z(c) {} \
	constexpr T3(T2 v, T c) : x(v.x), y(v.y), z(c) {} \
	constexpr T3(T a, T2 v) : x(a), y(v.x), z(v.y) {} \
	T2 _xy() const { return T2(x, y); } \
	T2 _yz() const { return T2(y, z); } \
	T2 _xz() const { return T2(x, z); } \
	T3 _xyz() const { return *this; } \
	__husk_ref2<T2, T> _set_xy() { return { x, y }; } \
	__husk_ref2<T2, T> _set_yz() { return { y, z }; } \
	__husk_ref2<T2, T> _set_xz() { return { x, z }; } \
	__husk_ref3<T3, T> _set_xyz() { return { x, y, z }; } \
}; \
struct alignas(4 * sizeof(T)) T4 { \
	T x, y, z, w; \
	T4() = default; \
	constexpr T4(T s) : x(s), y(s), z(s), w(s) {} \
	constexpr T4(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {} \
	constexpr T4(T3 v, T d) : x(v.x), y(v.y), z(v.z), w(d) {} \
	constexpr T4(T a, T3 v) : x(a), y(v.x), z(v.y), w(v.z) {} \
	constexpr T4(T2 v, T c, T d) : x(v.x), y(v.y), z(c), w(d) {} \
	constexpr T4(T2 a, T2 b) : x(a.x), y(a.y), z(b.x), w(b.y) {} \
	T2 _xy() const { return T2(x, y); } \
	T2 _yz() const { return T2(y, z); } \
	T2 _xz() const { return T2(x, z); } \
	T2 _zw() const { return T2(z, w); } \
	T3 _xyz() const { return T3(x, y, z); } \
	T3 _yzw() const { return T3(y, z, w); } \
	__husk_ref2<T2, T> _set_xy() { return { x, y }; } \
	__husk_ref2<T2, T> _set_yz() { return { y, z }; } \
	__husk_ref2<T2, T> _set_xz() { return { x, z }; } \
	__husk_ref2<T2, T> _set_zw() { return { z, w }; } \
	__husk_ref3<T3, T> _set_xyz() { return { x, y, z }; } \
	__husk_ref3<T3, T> _set_yzw() { return { y, z, w }; } \
};
__HUSK_DEFINE_VECTORS(float, __husk_float2, __husk_float3, __husk_float4)
__HUSK_DEFINE_VECTORS(int, __husk_int2, __husk_int3, __husk_int4)
__HUSK_DEFINE_VECTORS(uint, __husk_uint2, __husk_uint3, __husk_uint4)
#undef __HUSK_DEFINE_VECTORS

/* macros, because CUDA declares types with these names and other layouts */
#define float2 __husk_float2
#define float3 __husk_float3
#define float4 __husk_float4
#define int2 __husk_int2
#define int3 __husk_int3
#define int4 __husk_int4
#define uint2 __husk_uint2
#define uint3 __husk_uint3
#define uint4 __husk_uint4

/* Applies f to each component of a vector type. */
#define __HUSK_MAP2(V, f) V(f(x), f(y))
#define __HUSK_MAP3(V, f) V(f(x), f(y), f(z))
#define __HUSK_MAP4(V, f) V(f(x), f(y), f(z), f(w))

/* ---- Operators ---- */

#define __HUSK_DEFINE_OPERATOR(V, T, MAP, op, E, L, R) \
	inline V operator op(V a, V b) { return MAP(V, E); } \
	inline V operator op(V a, T b) { return MAP(V, L); } \
	inline V operator op(T a, V b) { return MAP(V, R); } \
	inline V& operator op##=(V& a, V b) { return a = a op b; } \
	inline V& operator op##=(V& a, T b) { return a = a op b; }

#define __HUSK_ADD_VV(c) a.c + b.c
#define __HUSK_ADD_VS(c) a.c + b
#define __HUSK_ADD_SV(c) a + b.c
#define __HUSK_SUB_VV(c) a.c - b.c
#define __HUSK_SUB_VS(c) a.c - b
#define __HUSK_SUB_SV(c) a - b.c
#define __HUSK_MUL_VV(c) a.c * b.c
#define __HUSK_MUL_VS(c) a.c * b
#define __HUSK_MUL_SV(c) a * b.c
#define __HUSK_DIV_VV(c) a.c / b.c
#define __HUSK_DIV_VS(c) a.c / b
#define __HUSK_DIV_SV(c) a / b.c
#define __HUSK_NEGATE(c) -a.c
#define __HUSK_ARITHMETIC(V, T, MAP) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, +, __HUSK_ADD_VV, __HUSK_ADD_VS, __HUSK_ADD_SV) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, -, __HUSK_SUB_VV, __HUSK_SUB_VS, __HUSK_SUB_SV) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, *, __HUSK_MUL_VV, __HUSK_MUL_VS, __HUSK_MUL_SV) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, /, __HUSK_DIV_VV, __HUSK_DIV_VS, __HUSK_DIV_SV)
__HUSK_ARITHMETIC(float2, float, __HUSK_MAP2)
__HUSK_ARITHMETIC(float3, float, __HUSK_MAP3)
__HUSK_ARITHMETIC(float4, float, __HUSK_MAP4)
__HUSK_ARITHMETIC(int2, int, __HUSK_MAP2)
__HUSK_ARITHMETIC(int3, int, __HUSK_MAP3)
__HUSK_ARITHMETIC(int4, int, __HUSK_MAP4)
__HUSK_ARITHMETIC(uint2, uint, __HUSK_MAP2)
__HUSK_ARITHMETIC(uint3, uint, __HUSK_MAP3)
__HUSK_ARITHMETIC(uint4, uint, __HUSK_MAP4)
inline float2 operator-(float2 a) { return __HUSK_MAP2(float2, __HUSK_NEGATE); }
inline float3 operator-(float3 a) { return __HUSK_MAP3(float3, __HUSK_NEGATE); }
inline float4 operator-(float4 a) { return __HUSK_MAP4(float4, __HUSK_NEGATE); }
inline int2 operator-(int2 a) { return __HUSK_MAP2(int2, __HUSK_NEGATE); }
inline int3 operator-(int3 a) { return __HUSK_MAP3(int3, __HUSK_NEGATE); }
inline int4 operator-(int4 a) { return __HUSK_MAP4(int4, __HUSK_NEGATE); }

#define __HUSK_BIT_OR_VV(c) a.c | b.c
#define __HUSK_BIT_OR_VS(c) a.c | b
#define __HUSK_BIT_OR_SV(c) a | b.c
#define __HUSK_BIT_AND_VV(c) a.c & b.c
#define __HUSK_BIT_AND_VS(c) a.c & b
#define __HUSK_BIT_AND_SV(c) a & b.c
#define __HUSK_BIT_XOR_VV(c) a.c ^ b.c
#define __HUSK_BIT_XOR_VS(c) a.c ^ b
#define __HUSK_BIT_XOR_SV(c) a ^ b.c
#define __HUSK_SHL_VV(c) a.c << b.c
#define __HUSK_SHL_VS(c) a.c << b
#define __HUSK_SHL_SV(c) a << b.c
#define __HUSK_SHR_VV(c) a.c >> b.c
#define __HUSK_SHR_VS(c) a.c >> b
#define __HUSK_SHR_SV(c) a >> b.c
#define __HUSK_BITWISE(V, T, MAP) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, |, __HUSK_BIT_OR_VV, __HUSK_BIT_OR_VS, __HUSK_BIT_OR_SV) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, &, __HUSK_BIT_AND_VV, __HUSK_BIT_AND_VS, __HUSK_BIT_AND_SV) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, ^, __HUSK_BIT_XOR_VV, __HUSK_BIT_XOR_VS, __HUSK_BIT_XOR_SV) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, <<, __HUSK_SHL_VV, __HUSK_SHL_VS, __HUSK_SHL_SV) \
	__HUSK_DEFINE_OPERATOR(V, T, MAP, >>, __HUSK_SHR_VV, __HUSK_SHR_VS, __HUSK_SHR_SV)
__HUSK_BITWISE(int2, int, __HUSK_MAP2)
__HUSK_BITWISE(int3, int, __HUSK_MAP3)
__HUSK_BITWISE(int4, int, __HUSK_MAP4)
__HUSK_BITWISE(uint2, uint, __HUSK_MAP2)
__HUSK_BITWISE(uint3, uint, __HUSK_MAP3)
__HUSK_BITWISE(uint4, uint, __HUSK_MAP4)

/* ---- Scalar functions ---- */

inline float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
inline int clamp(int x, int lo, int hi) { return min(max(x, lo), hi); }
inline uint clamp(uint x, uint lo, uint hi) { return min(max(x, lo), hi); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline float step(float edge, float x) { return x < edge ? 0.0f : 1.0f; }
inline float sign(float x) { return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f; }
inline float fract(float x) { return fminf(x - floorf(x), 0.99999994f); }
inline float smoothstep(float lo, float hi, float x)
{
	const float t = clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
	return t * t * (3.0f - 2.0f * t);
}

/* ---- Functions by component ---- */

#define __HUSK_UNARY(name) \
	inline float2 name(float2 v) { return float2(name(v.x), name(v.y)); } \
	inline float3 name(float3 v) { return float3(name(v.x), name(v.y), name(v.z)); } \
	inline float4 name(float4 v) { return float4(name(v.x), name(v.y), name(v.z), name(v.w)); }
__HUSK_UNARY(sqrt) __HUSK_UNARY(rsqrt) __HUSK_UNARY(exp) __HUSK_UNARY(exp2)
__HUSK_UNARY(log) __HUSK_UNARY(log2) __HUSK_UNARY(log10)
__HUSK_UNARY(sin) __HUSK_UNARY(cos) __HUSK_UNARY(tan) __HUSK_UNARY(asin) __HUSK_UNARY(acos) __HUSK_UNARY(atan)
__HUSK_UNARY(sinh) __HUSK_UNARY(cosh) __HUSK_UNARY(tanh)
__HUSK_UNARY(fabs) __HUSK_UNARY(floor) __HUSK_UNARY(ceil) __HUSK_UNARY(trunc) __HUSK_UNARY(round)
__HUSK_UNARY(fract) __HUSK_UNARY(sign)

#define __HUSK_BINARY_FOR(V2, V3, V4, name) \
	inline V2 name(V2 a, V2 b) { return V2(name(a.x, b.x), name(a.y, b.y)); } \
	inline V3 name(V3 a, V3 b) { return V3(name(a.x, b.x), name(a.y, b.y), name(a.z, b.z)); } \
	inline V4 name(V4 a, V4 b) \
	{ return V4(name(a.x, b.x), name(a.y, b.y), name(a.z, b.z), name(a.w, b.w)); }
#define __HUSK_BINARY(name) __HUSK_BINARY_FOR(float2, float3, float4, name)
#define __HUSK_BINARY_SCALAR(name) __HUSK_BINARY(name) \
	inline float2 name(float2 a, float s) { return name(a, float2(s)); } \
	inline float3 name(float3 a, float s) { return name(a, float3(s)); } \
	inline float4 name(float4 a, float s) { return name(a, float4(s)); }
__HUSK_BINARY_SCALAR(fmin) __HUSK_BINARY_SCALAR(fmax) __HUSK_BINARY_SCALAR(min) __HUSK_BINARY_SCALAR(max)
__HUSK_BINARY_SCALAR(pow)
__HUSK_BINARY(fmod) __HUSK_BINARY(atan2) __HUSK_BINARY(copysign) __HUSK_BINARY(step)
__HUSK_BINARY_FOR(int2, int3, int4, min) __HUSK_BINARY_FOR(int2, int3, int4, max)
__HUSK_BINARY_FOR(uint2, uint3, uint4, min) __HUSK_BINARY_FOR(uint2, uint3, uint4, max)

#define __HUSK_CLAMP(V) inline V clamp(V x, V lo, V hi) { return min(max(x, lo), hi); }
__HUSK_CLAMP(float2) __HUSK_CLAMP(float3) __HUSK_CLAMP(float4)
__HUSK_CLAMP(int2) __HUSK_CLAMP(int3) __HUSK_CLAMP(int4)
__HUSK_CLAMP(uint2) __HUSK_CLAMP(uint3) __HUSK_CLAMP(uint4)

#define __HUSK_TERNARY(V) \
	inline V clamp(V x, float lo, float hi) { return min(max(x, V(lo)), V(hi)); } \
	inline V mix(V a, V b, V t) { return a + (b - a) * t; } \
	inline V mix(V a, V b, float t) { return a + (b - a) * t; } \
	inline V smoothstep(V lo, V hi, V x) \
	{ const V t = clamp((x - lo) / (hi - lo), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }
__HUSK_TERNARY(float2) __HUSK_TERNARY(float3) __HUSK_TERNARY(float4)
inline float2 fma(float2 a, float2 b, float2 c)
{ return float2(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y)); }
inline float3 fma(float3 a, float3 b, float3 c)
{ return float3(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z)); }
inline float4 fma(float4 a, float4 b, float4 c)
{ return float4(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z), fma(a.w, b.w, c.w)); }

/* ---- Geometry ---- */

inline float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline float3 cross(float3 a, float3 b)
{ return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
#define __HUSK_GEOMETRIC(V) \
	inline float length(V v) { return sqrtf(dot(v, v)); } \
	inline float distance(V a, V b) { return length(a - b); } \
	inline V normalize(V v) { return v * rsqrt(dot(v, v)); }
__HUSK_GEOMETRIC(float2) __HUSK_GEOMETRIC(float3) __HUSK_GEOMETRIC(float4)
