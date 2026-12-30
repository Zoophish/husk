#include "husk/husk_rt.h"
#include "husk/husk_rt.hpp"

#include <cstring>
#include <vector>

static husk::Device* cpp(husk_device* d) { return (husk::Device*)d; }
static husk::Stream cpp(husk_stream s) { return { s.id }; }
static husk::rt::Accel cpp(husk_rt_accel a) { return { a.id }; }

static husk::rt::Geometry to_cpp(const husk_rt_geometry& in)
{
	husk::rt::Geometry out;
	out.kind = in.kind == HUSK_RT_AABBS
		? husk::rt::GeometryKind::AABBS : husk::rt::GeometryKind::TRIANGLES;
	out.data = { in.data.id };
	out.data_offset = in.data_offset;
	out.stride = in.stride;
	out.indices = { in.indices.id };
	out.index_offset = in.index_offset;
	out.vertices = in.vertices;
	out.count = in.count;
	out.opaque = in.opaque;
	return out;
}

static husk::rt::Instance to_cpp(const husk_rt_instance& in)
{
	husk::rt::Instance out;
	memcpy(out.transform, in.transform, sizeof(out.transform));
	out.blas = in.blas;
	out.mask = in.mask;
	out.user_id = in.user_id;
	out.opacity = in.opacity == HUSK_OPACITY_OPAQUE ? husk::rt::Opacity::OPAQUE
	            : in.opacity == HUSK_OPACITY_NON_OPAQUE ? husk::rt::Opacity::NON_OPAQUE
	            : husk::rt::Opacity::FROM_GEOMETRY;
	return out;
}

bool husk_rt_available(husk_device* device)
{
	return husk::rt::available(*cpp(device));
}

husk_rt_accel husk_rt_build_blas(husk_device* device, const husk_rt_geometry* geometry,
                              int count, husk_stream stream, unsigned flags)
{
	std::vector<husk::rt::Geometry> geometries((size_t)count);
	for (int i = 0; i < count; ++i)
		geometries[(size_t)i] = to_cpp(geometry[i]);
	return { husk::rt::build_blas(*cpp(device), geometries.data(), count, cpp(stream), flags).id };
}

husk_rt_accel husk_rt_build_tlas(husk_device* device, const husk_rt_instance* instances,
                              int count, const husk_rt_accel* blas, int blas_count,
                              husk_stream stream, unsigned flags)
{
	std::vector<husk::rt::Instance> inst((size_t)count);
	for (int i = 0; i < count; ++i)
		inst[(size_t)i] = to_cpp(instances[i]);
	std::vector<husk::rt::Accel> structures((size_t)blas_count);
	for (int i = 0; i < blas_count; ++i)
		structures[(size_t)i] = cpp(blas[i]);
	return { husk::rt::build_tlas(*cpp(device), inst.data(), count,
	                              structures.data(), blas_count, cpp(stream), flags).id };
}

bool husk_rt_compact(husk_device* device, husk_rt_accel* accels, int count, husk_stream stream)
{
	std::vector<husk::rt::Accel> structures((size_t)count);
	for (int i = 0; i < count; ++i)
		structures[(size_t)i] = cpp(accels[i]);
	const bool ok = husk::rt::compact(*cpp(device), structures.data(), count, cpp(stream));
	for (int i = 0; i < count; ++i)
		accels[i].id = structures[(size_t)i].id;
	return ok;
}

uint64_t husk_rt_handle(husk_device* device, husk_rt_accel accel)
{
	return husk::rt::handle(*cpp(device), cpp(accel));
}

void husk_rt_release(husk_device* device, husk_rt_accel accel)
{
	husk::rt::release(*cpp(device), cpp(accel));
}
