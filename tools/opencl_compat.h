/* OpenCL compatibility header, prepended to every kernel translated
   for OpenCL (tools/kernel_tool). */
#define float2(...) ((float2)(__VA_ARGS__))
#define float3(...) ((float3)(__VA_ARGS__))
#define float4(...) ((float4)(__VA_ARGS__))
#define int2(...) ((int2)(__VA_ARGS__))
#define int4(...) ((int4)(__VA_ARGS__))
#ifndef HUSK_PROF
#define HUSK_PROF 0
#define HUSK_PROF_ADD(zone, count)
#endif