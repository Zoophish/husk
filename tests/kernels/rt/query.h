#pragma once
/* Ray queries for the tests. An application writes its own, with a version
   for each target (husk_native_includes). */

struct rt_accel {
	ulong handle;
};

struct rt_ray {
	float3 origin;
	float tmin;
	float3 direction;       /* need not be normalised; t is in units of its length */
	float tmax;
};

struct rt_hit {
	float t;
	float2 barycentrics;    /* weights of a triangle's second and third vertex */
	uint instance;          /* Instance::user_id */
	uint geometry;          /* index of the geometry passed to build_blas */
	uint primitive;         /* index of the triangle or box in the geometry */
};

struct rt_candidate {
	rt_hit hit;             /* for boxes, the filter sets t and barycentrics */
	bool is_box;
	float3 origin;          /* the ray in instance space; t is unchanged */
	float3 direction;
};

/* Queries without a filter treat every triangle as opaque and ignore
   boxes. mask selects instances. hit is only written if the query
   returns true. */
bool rt_nearest(__global const rt_accel* accel, rt_ray ray, uint mask, __private rt_hit& hit);
bool rt_any(__global const rt_accel* accel, rt_ray ray, uint mask);

/* With a filter, a struct such as

     struct Cutout {
         __global const float* opacity;
         bool accept(__private rt_candidate& c) { return opacity[c.hit.primitive] > 0.5f; }
     };

   accept decides on every box and every triangle that is not opaque.
   Candidates come in any order, may come twice, and need not be the
   nearest. The filter is the caller's own object and may keep state. It
   must be a struct at file scope and not a template. */
template<typename Filter>
bool rt_nearest(__global const rt_accel* accel, rt_ray ray, uint mask, __private rt_hit& hit,
                __private Filter& filter);
template<typename Filter>
bool rt_any(__global const rt_accel* accel, rt_ray ray, uint mask, __private Filter& filter);
