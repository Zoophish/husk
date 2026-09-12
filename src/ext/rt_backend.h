#pragma once
#include "husk/husk_rt.hpp"
#include "../backend.h"

namespace husk { namespace rt {

class Backend : public Extension {
public:
	virtual Accel build_blas(const Geometry* geometry, int count, Stream stream) = 0;
	virtual Accel build_tlas(const Instance* instances, int count,
	                         const Accel* blas, int blas_count, Stream stream) = 0;
	virtual uint64_t handle(Accel accel) = 0;
	virtual void release(Accel accel) = 0;
	virtual bool inline_queries() = 0;
};

#ifdef HUSK_HAVE_METAL
Backend* metal_rt_backend(void* native);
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
