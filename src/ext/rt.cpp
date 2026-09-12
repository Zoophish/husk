#include "rt_backend.h"

namespace husk { namespace rt {

static Backend* backend_of(Device& device)
{
	BackendDevice* backend = device_backend(device);
	if (Extension* existing = backend->extension("rt"))
		return static_cast<Backend*>(existing);

	Backend* created = nullptr;
	switch (device.info().api) {
#ifdef HUSK_HAVE_METAL
	case Api::METAL:
		created = metal_rt_backend(backend->native());
		break;
#endif
#ifdef HUSK_HAVE_CUDA
	case Api::CUDA:
		created = cuda_rt_backend(backend->native());
		break;
#endif
	default:
		break;
	}
	if (created)
		backend->add_extension("rt", created);
	return created;
}

static Backend* require(Device& device, const char* operation)
{
	Backend* backend = backend_of(device);
	if (!backend)
		log_error("%s: no ray tracing on this device", operation);
	return backend;
}

bool available(Device& device)
{
	return backend_of(device) != nullptr;
}

bool inline_queries(Device& device)
{
	Backend* backend = backend_of(device);
	return backend && backend->inline_queries();
}

Accel build_blas(Device& device, const Geometry* geometry, int count, Stream stream)
{
	Backend* backend = require(device, "rt::build_blas");
	return backend ? backend->build_blas(geometry, count, stream) : Accel{};
}

Accel build_tlas(Device& device, const Instance* instances, int count,
                 const Accel* blas, int blas_count, Stream stream)
{
	Backend* backend = require(device, "rt::build_tlas");
	return backend ? backend->build_tlas(instances, count, blas, blas_count, stream) : Accel{};
}

uint64_t handle(Device& device, Accel accel)
{
	Backend* backend = require(device, "rt::handle");
	return backend ? backend->handle(accel) : 0;
}

void release(Device& device, Accel accel)
{
	if (Backend* backend = require(device, "rt::release"))
		backend->release(accel);
}

} } /* namespace husk::rt */
