#pragma once
#include "husk/husk_rt.hpp"
#include "../../backend.h"

#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace husk { namespace rt {

/* Bottom-level structures must outlive the top-level structures that use
   them. rt.cpp tracks this and calls release() once a structure is
   unused. */
class Backend : public Extension {
public:
	std::unordered_map<uint64_t, std::vector<Accel>> members;   /* top level -> bottom levels it uses */
	std::unordered_map<uint64_t, int> users;    /* bottom level -> top levels that use it */
	std::unordered_set<uint64_t> released;      /* released by the caller but still in use */

	std::unordered_set<uint64_t> compactable;   /* built with BUILD_ALLOW_COMPACTION */

	virtual Accel build_blas(const Geometry* geometry, int count, Stream stream, unsigned flags) = 0;
	virtual Accel build_tlas(const Instance* instances, int count,
	                         const Accel* blas, int blas_count, Stream stream,
	                         unsigned flags) = 0;

	/* Replaces the handles in accels, which are all compactable. */
	virtual bool compact(Accel* accels, int count, Stream stream) = 0;
	virtual uint64_t handle(Accel accel) = 0;
	virtual void release(Accel accel) = 0;
	virtual bool inline_queries() = 0;
};

#ifdef HUSK_HAVE_METAL4
Backend* metal_rt_backend(void* native);
#endif
#ifdef HUSK_HAVE_EMBREE
Backend* embree_rt_backend(void* native);
#endif
#ifdef HUSK_HAVE_CUDA
Backend* cuda_rt_backend(void* native);

/* OptiX device headers NVRTC resolves for ray tracing entries; the
   build embeds them (husk_toolchain_optix_embed). */
struct EmbeddedHeader {
	const char* name;
	const char* text;
};
extern const EmbeddedHeader optix_device_headers[];
extern const int optix_device_header_count;
#endif

} } /* namespace husk::rt */
