/* rt/query.h for OptiX, without filters */

struct rt_accel {
	ulong handle;
};

struct rt_ray {
	float3 origin;
	float tmin;
	float3 direction;
	float tmax;
};

struct rt_hit {
	float t;
	float2 barycentrics;
	uint instance;
	uint geometry;
	uint primitive;
};

#ifdef HUSK_OPTIX

/* Per-ray state, stored in the kernel's stack frame. The payload holds a
   pointer to it. */
struct __husk_rt_state {
	rt_hit hit;
	bool found;
};

inline __husk_rt_state& __husk_rt_payload()
{
	return *(__husk_rt_state*)husk_rt_payload_pointer();
}

/* The parts of a hit that every OptiX program can query. */
inline rt_hit __husk_rt_here(float t)
{
	rt_hit hit;
	hit.t = t;
	hit.barycentrics = float2(0.0f);
	hit.instance = optixGetInstanceId();
	hit.geometry = optixGetSbtGASIndex();
	hit.primitive = optixGetPrimitiveIndex();
	return hit;
}

inline float2 __husk_rt_weights()
{
	const auto weights = optixGetTriangleBarycentrics();
	return float2(weights.x, weights.y);
}

extern "C" __global__ void __closesthit__husk()
{
	__husk_rt_state& state = __husk_rt_payload();
	state.found = true;
	state.hit = __husk_rt_here(optixGetRayTmax());
	state.hit.barycentrics = __husk_rt_weights();
}

/* Queries without a filter ignore boxes. */
extern "C" __global__ void __intersection__husk() {}

inline bool __husk_rt_trace(const rt_accel* accel, rt_ray ray, uint mask, uint flags,
                            rt_hit& hit)
{
	__husk_rt_state state;
	state.found = false;
	uint p0, p1;
	husk_rt_pointer_payload(&state, &p0, &p1);
	optixTrace(accel->handle, husk_rt_float3(ray.origin), husk_rt_float3(ray.direction),
		ray.tmin, ray.tmax, 0.0f, OptixVisibilityMask(mask & 0xffu), flags,
		0, 0, 0, p0, p1);
	if (state.found)
		hit = state.hit;
	return state.found;
}

inline bool rt_nearest(const rt_accel* accel, rt_ray ray, uint mask, rt_hit& hit)
{
	return __husk_rt_trace(accel, ray, mask, OPTIX_RAY_FLAG_DISABLE_ANYHIT, hit);
}

inline bool rt_any(const rt_accel* accel, rt_ray ray, uint mask)
{
	rt_hit hit;
	return __husk_rt_trace(accel, ray, mask,
		OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, hit);
}

#endif /* HUSK_OPTIX */
