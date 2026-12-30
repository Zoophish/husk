/* rt/query.h for Embree, without filters */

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

inline RTCRay __husk_ray(const rt_ray& r, uint mask)
{
	return { r.origin.x, r.origin.y, r.origin.z, r.tmin,
		r.direction.x, r.direction.y, r.direction.z, 0.0f, r.tmax, mask, 0, 0 };
}

inline bool rt_nearest(const rt_accel* accel, rt_ray ray, uint mask, rt_hit& hit)
{
	const husk_rt_scene& top = *(const husk_rt_scene*)accel->handle;
	RTCRayHit query;
	query.ray = __husk_ray(ray, mask);
	query.hit.geomID = RTC_INVALID_GEOMETRY_ID;
	query.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
	rtcIntersect1(top.scene, &query);
	if (query.hit.geomID == RTC_INVALID_GEOMETRY_ID)
		return false;
	hit.t = query.ray.tfar;
	hit.barycentrics = float2(query.hit.u, query.hit.v);
	hit.instance = top.user_ids[query.hit.instID[0]];
	hit.geometry = query.hit.geomID;
	hit.primitive = query.hit.primID;
	return true;
}

inline bool rt_any(const rt_accel* accel, rt_ray ray, uint mask)
{
	RTCRay query = __husk_ray(ray, mask);
	rtcOccluded1(((const husk_rt_scene*)accel->handle)->scene, &query);
	return query.tfar < 0.0f;
}
