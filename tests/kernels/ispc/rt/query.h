/* rt/query.h for ISPC: Embree traces a packet of rays per call */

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

/* Every item traces the same scene. */
inline const uniform husk_rt_scene* uniform __husk_scene(const uniform rt_accel* accel)
{
	uniform uint64 scene = 0;
	const uint64 handle = accel->handle;
	foreach_unique (h in handle)
		scene = h;
	return (const uniform husk_rt_scene* uniform)scene;
}

inline void __husk_ray(RTCRay& q, rt_ray r, uint mask)
{
	q.org_x = r.origin.x;
	q.org_y = r.origin.y;
	q.org_z = r.origin.z;
	q.tnear = r.tmin;
	q.dir_x = r.direction.x;
	q.dir_y = r.direction.y;
	q.dir_z = r.direction.z;
	q.time = 0.0f;
	q.tfar = r.tmax;
	q.mask = mask;
	q.id = 0;
	q.flags = 0;
}

inline bool rt_nearest(const uniform rt_accel* accel, rt_ray ray, uint mask, rt_hit& hit)
{
	const uniform husk_rt_scene* uniform top = __husk_scene(accel);
	RTCRayHit query;
	__husk_ray(query.ray, ray, mask);
	query.hit.geomID = RTC_INVALID_GEOMETRY_ID;
	query.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
	rtcIntersectV(top->scene, &query);
	if (query.hit.geomID == RTC_INVALID_GEOMETRY_ID)
		return false;
	hit.t = query.ray.tfar;
	hit.barycentrics = float2(query.hit.u, query.hit.v);
	hit.instance = top->user_ids[query.hit.instID[0]];
	hit.geometry = query.hit.geomID;
	hit.primitive = query.hit.primID;
	return true;
}

inline bool rt_any(const uniform rt_accel* accel, rt_ray ray, uint mask)
{
	RTCRay query;
	__husk_ray(query, ray, mask);
	const uniform husk_rt_scene* uniform top = __husk_scene(accel);
	rtcOccludedV(top->scene, &query);
	return query.tfar < 0.0f;
}
