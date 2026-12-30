/* rt/query.h for Metal */
#include <metal_raytracing>

struct rt_accel {
	raytracing::instance_acceleration_structure handle;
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

struct rt_candidate {
	rt_hit hit;
	bool is_box;
	float3 origin;
	float3 direction;
};

typedef raytracing::intersector<raytracing::triangle_data, raytracing::instancing> __husk_intersector;

inline raytracing::ray __husk_ray(rt_ray r)
{
	return raytracing::ray(r.origin, r.direction, r.tmin, r.tmax);
}

/* Queries without a filter only test triangles and treat them as opaque. */
inline void __husk_triangles_only(thread __husk_intersector& i)
{
	i.force_opacity(raytracing::forced_opacity::opaque);
	i.set_geometry_cull_mode(raytracing::geometry_cull_mode::bounding_box);
}

inline bool rt_nearest(const device rt_accel* accel, rt_ray ray, uint mask, thread rt_hit& hit)
{
	__husk_intersector i;
	__husk_triangles_only(i);
	const auto found = i.intersect(__husk_ray(ray), accel->handle, mask);
	if (found.type == raytracing::intersection_type::none)
		return false;
	hit.t = found.distance;
	hit.barycentrics = found.triangle_barycentric_coord;
	hit.instance = found.user_instance_id;
	hit.geometry = found.geometry_id;
	hit.primitive = found.primitive_id;
	return true;
}

inline bool rt_any(const device rt_accel* accel, rt_ray ray, uint mask)
{
	__husk_intersector i;
	__husk_triangles_only(i);
	i.accept_any_intersection(true);
	return i.intersect(__husk_ray(ray), accel->handle, mask).type !=
		raytracing::intersection_type::none;
}

template<typename Filter>
inline bool __husk_query(const device rt_accel* accel, rt_ray ray, uint mask, bool any,
                         thread rt_hit& hit, thread Filter& filter)
{
	raytracing::intersection_params params;
	params.accept_any_intersection(any);
	raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q;
	q.reset(__husk_ray(ray), accel->handle, mask, params);
	float2 on_box = float2(0.0f);
	while (q.next()) {   /* valid until the traversal ends */
		const bool found = q.get_committed_intersection_type() !=
			raytracing::intersection_type::none;
		const float nearest = found ? q.get_committed_distance() : ray.tmax;
		rt_candidate c;
		c.is_box = q.get_candidate_intersection_type() ==
			raytracing::intersection_type::bounding_box;
		c.hit.t = c.is_box ? nearest : q.get_candidate_triangle_distance();
		c.hit.barycentrics = c.is_box ? float2(0.0f) : q.get_candidate_triangle_barycentric_coord();
		c.hit.instance = q.get_candidate_user_instance_id();
		c.hit.geometry = q.get_candidate_geometry_id();
		c.hit.primitive = q.get_candidate_primitive_id();
		c.origin = q.get_candidate_ray_origin();
		c.direction = q.get_candidate_ray_direction();
		if (!filter.accept(c))
			continue;
		if (!c.is_box) {
			q.commit_triangle_intersection();
		} else if (c.hit.t > ray.tmin && c.hit.t < nearest) {
			q.commit_bounding_box_intersection(c.hit.t);
			on_box = c.hit.barycentrics;
		}
	}
	const auto type = q.get_committed_intersection_type();
	if (type == raytracing::intersection_type::none)
		return false;
	hit.t = q.get_committed_distance();
	hit.barycentrics = type == raytracing::intersection_type::triangle
		? q.get_committed_triangle_barycentric_coord() : on_box;
	hit.instance = q.get_committed_user_instance_id();
	hit.geometry = q.get_committed_geometry_id();
	hit.primitive = q.get_committed_primitive_id();
	return true;
}

template<typename Filter>
inline bool rt_nearest(const device rt_accel* accel, rt_ray ray, uint mask, thread rt_hit& hit,
                       thread Filter& filter)
{
	return __husk_query(accel, ray, mask, false, hit, filter);
}

template<typename Filter>
inline bool rt_any(const device rt_accel* accel, rt_ray ray, uint mask, thread Filter& filter)
{
	rt_hit hit;
	return __husk_query(accel, ray, mask, true, hit, filter);
}
