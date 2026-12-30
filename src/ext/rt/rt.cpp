#include "rt_backend.h"

namespace husk { namespace rt {

static Backend* backend_of(Device& device)
{
	BackendDevice* backend = device_backend(device);
	if (Extension* existing = backend->extension("rt"))
		return static_cast<Backend*>(existing);

	Backend* created = nullptr;
	switch (device.info().api) {
#ifdef HUSK_HAVE_METAL4
	case Api::METAL:
		created = metal_rt_backend(backend->native());
		break;
#endif
#ifdef HUSK_HAVE_CUDA
	case Api::CUDA:
		created = cuda_rt_backend(backend->native());
		break;
#endif
#ifdef HUSK_HAVE_EMBREE
	case Api::NATIVE:
	case Api::ISPC:
		created = embree_rt_backend(backend->native());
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
	if (!backend) {
		log_error("%s: no ray tracing on this device", operation);
		return nullptr;
	}
	const std::shared_ptr<Fault>& fault = device_backend(device)->fault();
	if (fault->raised()) {
		log_error("%s refused: the device failed earlier (%s)", operation, fault->reason().c_str());
		return nullptr;
	}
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

Accel build_blas(Device& device, const Geometry* geometry, int count, Stream stream, unsigned flags)
{
	Backend* backend = require(device, "rt::build_blas");
	if (!backend)
		return {};
	const Accel blas = backend->build_blas(geometry, count, stream, flags);
	if (blas && (flags & BUILD_ALLOW_COMPACTION))
		backend->compactable.insert(blas.id);
	return blas;
}

Accel build_tlas(Device& device, const Instance* instances, int count,
                 const Accel* blas, int blas_count, Stream stream, unsigned flags)
{
	Backend* backend = require(device, "rt::build_tlas");
	if (!backend)
		return {};
	for (int i = 0; i < blas_count; ++i) {
		if (backend->released.count(blas[i].id)) {
			log_error("rt::build_tlas: structure %d has been released", i);
			return {};
		}
	}
	const Accel tlas = backend->build_tlas(instances, count, blas, blas_count, stream, flags);
	if (tlas) {
		if (flags & BUILD_ALLOW_COMPACTION)
			backend->compactable.insert(tlas.id);
		backend->members[tlas.id].assign(blas, blas + blas_count);
		for (int i = 0; i < blas_count; ++i)
			backend->users[blas[i].id]++;
	}
	return tlas;
}

bool compact(Device& device, Accel* accels, int count, Stream stream)
{
	Backend* backend = require(device, "rt::compact");
	if (!backend)
		return false;
	for (int i = 0; i < count; ++i) {
		const char* reason = !backend->compactable.count(accels[i].id)
			? "was not built with BUILD_ALLOW_COMPACTION, or is already compact"
			: backend->users.count(accels[i].id) ? "is used by a top-level structure" : nullptr;
		if (reason) {
			log_error("rt::compact: structure %d %s", i, reason);
			return false;
		}
	}
	const std::vector<Accel> before(accels, accels + count);
	const bool ok = count <= 0 || backend->compact(accels, count, stream);
	for (int i = 0; i < count; ++i) {
		const bool moved = accels[i] != before[(size_t)i];
		if (ok || moved)
			backend->compactable.erase(before[(size_t)i].id);
		if (!moved)
			continue;
		const auto it = backend->members.find(before[(size_t)i].id);
		if (it != backend->members.end()) {   /* top-level */
			std::vector<Accel> members = std::move(it->second);
			backend->members.erase(it);
			backend->members[accels[i].id] = std::move(members);
		}
	}
	return ok;
}

uint64_t handle(Device& device, Accel accel)
{
	Backend* backend = require(device, "rt::handle");
	return backend ? backend->handle(accel) : 0;
}

void release(Device& device, Accel accel)
{
	Backend* backend = require(device, "rt::release");
	if (!backend || !accel)
		return;
	backend->compactable.erase(accel.id);
	if (backend->users.count(accel.id)) {
		if (!backend->released.insert(accel.id).second)
			log_error("rt::release: structure %llu has been released",
				(unsigned long long)accel.id);
		return;
	}
	std::vector<Accel> members;
	const auto it = backend->members.find(accel.id);
	if (it != backend->members.end()) {
		members = it->second;
		backend->members.erase(it);
	}
	backend->release(accel);
	for (Accel member : members) {
		if (--backend->users[member.id] > 0)
			continue;
		backend->users.erase(member.id);
		if (backend->released.erase(member.id))
			backend->release(member);
	}
}

} } /* namespace husk::rt */
