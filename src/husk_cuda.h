#pragma once
/* The CUDA backend as extensions (src/ext) see it; BackendDevice::native()
   on a device whose info().api is Api::CUDA. Types match cuda.h. Also its
   compiler, for the kernel tool. */

#include "husk/husk.hpp"

#include <string>

typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;
typedef unsigned long long CUdeviceptr;

namespace husk { namespace cuda {

/* A translation to PTX for HUSK_CUDA_ARCH, or compute_75 without it, with
   options beyond the backend's own. Needs NVRTC but no device. Empty on
   failure. Defined with HUSK_CUDA_NVRTC. */
std::string compile_translation(const char* name, const char* source,
                                const char* const* options, int option_count);

/* One dispatch of an entry the launcher claims; arguments packed as
   the kernel tool lays out the entry's parameter struct. */
struct Launch {
	const char* program;
	const char* kernel;
	const std::string* source;   /* the program's translation */
	const void* params;
	size_t params_size;
	unsigned work_dim;
	const size_t* global_size;
	Stream stream;
};

/* An extension that dispatches entries of its own, absent from the
   module the backend built. */
class Launcher {
public:
	virtual ~Launcher() {}
	virtual bool claims(const char* program, const char* kernel, const std::string& source) = 0;
	virtual bool launch(const Launch& launch) = 0;
	/* the program was rebuilt */
	virtual void forget(const char* program) = 0;
};

class Context {
public:
	virtual ~Context() {}

	virtual CUcontext context() = 0;

	virtual void make_current() = 0;

	/* null for an invalid handle */
	virtual CUstream stream(Stream handle) = 0;

	/* 0 for an invalid handle */
	virtual CUdeviceptr pointer(Buffer handle) = 0;

	virtual CUdeviceptr alloc(size_t bytes) = 0;

	/* Copy in order with the stream's work. */
	virtual bool upload(CUdeviceptr dst, const void* data, size_t bytes, Stream stream) = 0;

	/* The data is valid after the stream finishes. */
	virtual bool download(void* data, CUdeviceptr src, size_t bytes, Stream stream) = 0;

	/* Free once the stream's submitted work completes; the null stream
	   waits for every stream. */
	virtual void retire(Stream stream, CUdeviceptr ptr) = 0;

	virtual bool finish(Stream stream) = 0;

	/* CUDA C++ to PTX for this device, with options and named headers
	   beyond the backend's own; empty on failure. */
	virtual std::string compile(const char* name, const char* source,
	                            const char* const* options, int option_count,
	                            const char* const* headers, const char* const* header_names,
	                            int header_count) = 0;

	/* <program>.<extension> from the program directory, built from the
	   program's translation; empty if there is none. */
	virtual std::string prebuilt(const char* program, const char* extension) = 0;

	virtual void set_launcher(Launcher* launcher) = 0;
};

} } /* namespace husk::cuda */
