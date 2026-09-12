/* The rt extension's additions to CUDA translations: the OptiX device
   header ahead of the dialect's vector types, and the raygen work-item
   query. */
#ifdef HUSK_OPTIX
#define OPTIX_INCLUDE_COOPERATIVE_VECTOR 0   /* wants cuda_fp16.h, which NVRTC lacks */
#include <optix_device.h>
#define get_global_id(d) (__husk_dim(optixGetLaunchIndex(), (d)) + __gwo.v[(d)])

/* The payload carries a pointer to per-ray state in the entry's frame. */
__forceinline__ void husk_rt_pointer_payload(const void* p, unsigned* p0, unsigned* p1)
{
	const unsigned long long v = (unsigned long long)p;
	*p0 = (unsigned)(v >> 32);
	*p1 = (unsigned)v;
}
__forceinline__ void* husk_rt_payload_pointer()
{
	return (void*)(((unsigned long long)optixGetPayload_0() << 32) | optixGetPayload_1());
}
#endif
