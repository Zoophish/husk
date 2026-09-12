#define HUSK_KERNEL 1
#define __kernel extern "C" __global__
#define __global
#define __constant const
#define __local __shared__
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

struct __husk_gwo_t { uint v[4]; };
__forceinline__ uint __husk_dim(const uint3 v, int d) { return d == 0 ? v.x : d == 1 ? v.y : v.z; }
__forceinline__ uint __husk_dim(const dim3 v, int d) { return d == 0 ? v.x : d == 1 ? v.y : v.z; }
/* an extension's compatibility header may define these first */
#ifndef get_global_id
#define get_global_id(d) (__husk_dim(blockIdx, (d)) * __husk_dim(blockDim, (d)) \
	+ __husk_dim(threadIdx, (d)) + __gwo.v[(d)])
#endif
#define get_local_id(d) __husk_dim(threadIdx, (d))
#define get_group_id(d) __husk_dim(blockIdx, (d))
#define get_local_size(d) __husk_dim(blockDim, (d))
#define CLK_LOCAL_MEM_FENCE 0
#define CLK_GLOBAL_MEM_FENCE 0
#define barrier(flags) __syncthreads()

/* Swizzles translate to accessor methods (the tool rewrites .xyz to
   ._xyz()); pointer proxies carry writes through. */
struct alignas(8) __husk_float2 {
	float x, y;
	__husk_float2() = default;
	__husk_float2(float s) { x = s; y = s; }
	__husk_float2(float a, float b) { x = a; y = b; }
};
struct __husk_sw2 {
	float* p;
	operator __husk_float2() const { return __husk_float2(p[0], p[1]); }
	__husk_sw2& operator=(const __husk_float2& v) { p[0] = v.x; p[1] = v.y; return *this; }
};
struct alignas(16) __husk_float3 {
	float x, y, z;
	__husk_float3() = default;
	__husk_float3(float s) { x = s; y = s; z = s; }
	__husk_float3(float a, float b, float c) { x = a; y = b; z = c; }
	__husk_sw2 _xy() { return { &x }; }
	__husk_float2 _xy() const { return __husk_float2(x, y); }
	__husk_float3 _xyz() const { return *this; }
};
struct __husk_sw3 {
	float* p;
	operator __husk_float3() const { return __husk_float3(p[0], p[1], p[2]); }
	__husk_sw3& operator=(const __husk_float3& v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; return *this; }
};
struct alignas(16) __husk_float4 {
	float x, y, z, w;
	__husk_float4() = default;
	__husk_float4(float s) { x = s; y = s; z = s; w = s; }
	__husk_float4(float a, float b, float c, float d) { x = a; y = b; z = c; w = d; }
	__husk_float4(const __husk_float3& v, float d) { x = v.x; y = v.y; z = v.z; w = d; }
	__husk_float4(const __husk_float2& v, float c, float d) { x = v.x; y = v.y; z = c; w = d; }
	__husk_float4(const __husk_float2& a, const __husk_float2& b) { x = a.x; y = a.y; z = b.x; w = b.y; }
	__husk_sw3 _xyz() { return { &x }; }
	__husk_float3 _xyz() const { return __husk_float3(x, y, z); }
	__husk_sw2 _xy() { return { &x }; }
	__husk_float2 _xy() const { return __husk_float2(x, y); }
	__husk_sw2 _zw() { return { &z }; }
	__husk_float2 _zw() const { return __husk_float2(z, w); }
};
struct alignas(8) __husk_int2 {
	int x, y;
	__husk_int2() = default;
	__husk_int2(int s) { x = s; y = s; }
	__husk_int2(int a, int b) { x = a; y = b; }
};
struct alignas(16) __husk_int4 {
	int x, y, z, w;
	__husk_int4() = default;
	__husk_int4(int s) { x = s; y = s; z = s; w = s; }
	__husk_int4(int a, int b, int c, int d) { x = a; y = b; z = c; w = d; }
};

#define float2 __husk_float2
#define float3 __husk_float3
#define float4 __husk_float4
#define int2 __husk_int2
#define int4 __husk_int4

inline float2 operator+(float2 a, float2 b) { return float2(a.x + b.x, a.y + b.y); }
inline float2 operator-(float2 a, float2 b) { return float2(a.x - b.x, a.y - b.y); }
inline float2 operator*(float2 a, float2 b) { return float2(a.x * b.x, a.y * b.y); }
inline float2 operator/(float2 a, float2 b) { return float2(a.x / b.x, a.y / b.y); }
inline float2 operator*(float2 a, float s) { return float2(a.x * s, a.y * s); }
inline float2 operator*(float s, float2 a) { return float2(s * a.x, s * a.y); }
inline float2 operator/(float2 a, float s) { return float2(a.x / s, a.y / s); }
inline float2 operator/(float s, float2 a) { return float2(s / a.x, s / a.y); }
inline float2 operator+(float2 a, float s) { return float2(a.x + s, a.y + s); }
inline float2 operator+(float s, float2 a) { return float2(s + a.x, s + a.y); }
inline float2 operator-(float2 a, float s) { return float2(a.x - s, a.y - s); }
inline float2 operator-(float s, float2 a) { return float2(s - a.x, s - a.y); }
inline float2 operator-(float2 a) { return float2(-a.x, -a.y); }
inline float2& operator+=(float2& a, float2 b) { a.x += b.x; a.y += b.y; return a; }
inline float2& operator-=(float2& a, float2 b) { a.x -= b.x; a.y -= b.y; return a; }
inline float2& operator*=(float2& a, float s) { a.x *= s; a.y *= s; return a; }

inline float3 operator+(float3 a, float3 b) { return float3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline float3 operator-(float3 a, float3 b) { return float3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline float3 operator*(float3 a, float3 b) { return float3(a.x * b.x, a.y * b.y, a.z * b.z); }
inline float3 operator/(float3 a, float3 b) { return float3(a.x / b.x, a.y / b.y, a.z / b.z); }
inline float3 operator*(float3 a, float s) { return float3(a.x * s, a.y * s, a.z * s); }
inline float3 operator*(float s, float3 a) { return float3(s * a.x, s * a.y, s * a.z); }
inline float3 operator/(float3 a, float s) { return float3(a.x / s, a.y / s, a.z / s); }
inline float3 operator/(float s, float3 a) { return float3(s / a.x, s / a.y, s / a.z); }
inline float3 operator+(float3 a, float s) { return float3(a.x + s, a.y + s, a.z + s); }
inline float3 operator+(float s, float3 a) { return float3(s + a.x, s + a.y, s + a.z); }
inline float3 operator-(float3 a, float s) { return float3(a.x - s, a.y - s, a.z - s); }
inline float3 operator-(float s, float3 a) { return float3(s - a.x, s - a.y, s - a.z); }
inline float3 operator-(float3 a) { return float3(-a.x, -a.y, -a.z); }
inline float3& operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
inline float3& operator-=(float3& a, float3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
inline float3& operator*=(float3& a, float3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; return a; }
inline float3& operator*=(float3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }
inline float3& operator/=(float3& a, float s) { a.x /= s; a.y /= s; a.z /= s; return a; }

inline float4 operator+(float4 a, float4 b) { return float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
inline float4 operator-(float4 a, float4 b) { return float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
inline float4 operator*(float4 a, float4 b) { return float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
inline float4 operator*(float4 a, float s) { return float4(a.x * s, a.y * s, a.z * s, a.w * s); }
inline float4 operator*(float s, float4 a) { return float4(s * a.x, s * a.y, s * a.z, s * a.w); }
inline float4 operator/(float4 a, float s) { return float4(a.x / s, a.y / s, a.z / s, a.w / s); }
inline float4 operator/(float s, float4 a) { return float4(s / a.x, s / a.y, s / a.z, s / a.w); }
inline float4 operator+(float4 a, float s) { return float4(a.x + s, a.y + s, a.z + s, a.w + s); }
inline float4 operator+(float s, float4 a) { return float4(s + a.x, s + a.y, s + a.z, s + a.w); }
inline float4 operator-(float4 a, float s) { return float4(a.x - s, a.y - s, a.z - s, a.w - s); }
inline float4 operator-(float s, float4 a) { return float4(s - a.x, s - a.y, s - a.z, s - a.w); }
inline float4 operator-(float4 a) { return float4(-a.x, -a.y, -a.z, -a.w); }
inline float4& operator+=(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; return a; }
inline float4& operator*=(float4& a, float s) { a.x *= s; a.y *= s; a.z *= s; a.w *= s; return a; }

inline float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline float3 cross(float3 a, float3 b)
{ return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
inline float length(float2 a) { return sqrtf(dot(a, a)); }
inline float length(float3 a) { return sqrtf(dot(a, a)); }
inline float length(float4 a) { return sqrtf(dot(a, a)); }
inline float2 normalize(float2 a) { return a * rsqrtf(dot(a, a)); }
inline float3 normalize(float3 a) { return a * rsqrtf(dot(a, a)); }
inline float4 normalize(float4 a) { return a * (1.0f / sqrtf(dot(a, a))); }

inline float2 fmin(float2 a, float2 b) { return float2(fminf(a.x, b.x), fminf(a.y, b.y)); }
inline float2 fmax(float2 a, float2 b) { return float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y)); }
inline float3 fmin(float3 a, float3 b) { return float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
inline float3 fmax(float3 a, float3 b) { return float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
inline float4 fmin(float4 a, float4 b)
{ return float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)); }
inline float4 fmax(float4 a, float4 b)
{ return float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)); }
inline float clamp(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }
inline float2 clamp(float2 v, float lo, float hi) { return fmin(fmax(v, float2(lo)), float2(hi)); }
inline float3 clamp(float3 v, float lo, float hi) { return fmin(fmax(v, float3(lo)), float3(hi)); }
inline float4 clamp(float4 v, float lo, float hi) { return fmin(fmax(v, float4(lo)), float4(hi)); }
inline float3 clamp(float3 v, float3 lo, float3 hi) { return fmin(fmax(v, lo), hi); }
inline int clamp(int v, int lo, int hi) { return min(max(v, lo), hi); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline float2 mix(float2 a, float2 b, float t) { return a + (b - a) * t; }
inline float3 mix(float3 a, float3 b, float t) { return a + (b - a) * t; }
inline float4 mix(float4 a, float4 b, float t) { return a + (b - a) * t; }
inline float3 mix(float3 a, float3 b, float3 t) { return a + (b - a) * t; }
inline float2 min(float2 a, float2 b) { return fmin(a, b); }
inline float3 min(float3 a, float3 b) { return fmin(a, b); }
inline float4 min(float4 a, float4 b) { return fmin(a, b); }
inline float2 max(float2 a, float2 b) { return fmax(a, b); }
inline float3 max(float3 a, float3 b) { return fmax(a, b); }
inline float4 max(float4 a, float4 b) { return fmax(a, b); }
inline float2 min(float2 a, float s) { return fmin(a, float2(s)); }
inline float3 min(float3 a, float s) { return fmin(a, float3(s)); }
inline float4 min(float4 a, float s) { return fmin(a, float4(s)); }
inline float2 max(float2 a, float s) { return fmax(a, float2(s)); }
inline float3 max(float3 a, float s) { return fmax(a, float3(s)); }
inline float4 max(float4 a, float s) { return fmax(a, float4(s)); }
inline float2 fabs(float2 a) { return float2(fabsf(a.x), fabsf(a.y)); }
inline float3 fabs(float3 a) { return float3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
inline float4 fabs(float4 a) { return float4(fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w)); }
inline float2 floor(float2 a) { return float2(floorf(a.x), floorf(a.y)); }
inline float3 floor(float3 a) { return float3(floorf(a.x), floorf(a.y), floorf(a.z)); }
inline float2 sqrt(float2 a) { return float2(sqrtf(a.x), sqrtf(a.y)); }
inline float3 sqrt(float3 a) { return float3(sqrtf(a.x), sqrtf(a.y), sqrtf(a.z)); }
inline float4 sqrt(float4 a) { return float4(sqrtf(a.x), sqrtf(a.y), sqrtf(a.z), sqrtf(a.w)); }
inline float3 exp(float3 a) { return float3(expf(a.x), expf(a.y), expf(a.z)); }
inline float4 exp(float4 a) { return float4(expf(a.x), expf(a.y), expf(a.z), expf(a.w)); }
inline float3 log2(float3 a) { return float3(log2f(a.x), log2f(a.y), log2f(a.z)); }
inline float3 pow(float3 a, float3 b) { return float3(powf(a.x, b.x), powf(a.y, b.y), powf(a.z, b.z)); }
inline float3 pow(float3 a, float s) { return float3(powf(a.x, s), powf(a.y, s), powf(a.z, s)); }

inline float vload_half(size_t i, const half* p)
{ float f; ushort h = p[i]; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
inline void vstore_half(float v, size_t i, half* p)
{ ushort h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v)); p[i] = h; }
inline float as_float(uint x) { return __uint_as_float(x); }
inline float as_float(int x) { return __int_as_float(x); }
inline uint as_uint(float x) { return __float_as_uint(x); }
inline int as_int(float x) { return __float_as_int(x); }
/* volatile parameters accept plain pointers too */
inline uint atomic_inc(volatile uint* p) { return atomicAdd((uint*)p, 1u); }
inline int atomic_inc(volatile int* p) { return atomicAdd((int*)p, 1); }
inline uint atomic_add(volatile uint* p, uint v) { return atomicAdd((uint*)p, v); }
inline int atomic_add(volatile int* p, int v) { return atomicAdd((int*)p, v); }
inline uint atomic_or(volatile uint* p, uint v) { return atomicOr((uint*)p, v); }
inline uint atomic_min(volatile uint* p, uint v) { return atomicMin((uint*)p, v); }
inline int atomic_min(volatile int* p, int v) { return atomicMin((int*)p, v); }
inline uint clz(uint x) { return (uint)__clz((int)x); }
#define HUSK_HAVE_SUB_GROUPS 1
inline uint sub_group_reduce_add(uint v)
{
	const unsigned mask = __activemask();
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
	return v;
}
#ifndef HUSK_PROF
#define HUSK_PROF 0
#define HUSK_PROF_ADD(zone, count)
#endif