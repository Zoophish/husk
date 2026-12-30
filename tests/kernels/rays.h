#pragma once
#include "rt/query.h"

struct Ray {
	float3 origin;
	float3 direction;
};

struct Result {
	float t;
	float pad;
	float u, v;      /* barycentrics */
	uint instance;
	uint geometry;
	uint primitive;
	uint pad2;
	uint found;      /* 1: nearest, 2: any */
	uint asked;      /* 1 if the filter was called */
};

inline void store(__global Result* out, rt_hit hit, uint found, uint asked)
{
	Result r = { hit.t, 0.0f, hit.barycentrics.x, hit.barycentrics.y, hit.instance, hit.geometry, hit.primitive, 0u, found, asked };
	*out = r;
}
