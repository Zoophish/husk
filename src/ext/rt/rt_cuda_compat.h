/* Included ahead of the other headers in CUDA translations. OptiX's
   header must see CUDA's vector types before compat/vector_compat.h replaces
   them. */
#ifdef HUSK_OPTIX
#define OPTIX_INCLUDE_COOPERATIVE_VECTOR 0   /* wants cuda_fp16.h, which NVRTC lacks */
#include <optix_device.h>

/* The global work offset an entry is launched with. */
struct __husk_launch_item {
	unsigned offset[4];
	unsigned get_global_id(unsigned d) const
	{
		const uint3 index = optixGetLaunchIndex();
		return (d == 0 ? index.x : d == 1 ? index.y : index.z) + offset[d];
	}
};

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

/* CUDA's own float3, which compat/vector_compat.h hides. */
template<typename Vector>
__forceinline__ float3 husk_rt_float3(const Vector& v)
{
	return make_float3(v.x, v.y, v.z);
}
#endif
