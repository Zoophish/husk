#pragma once
/* The Metal backend as extensions (src/ext) see it; BackendDevice::native()
   on a device whose info().api is Api::METAL. Calls take the device's
   lock themselves. */

#include "husk/husk.hpp"

#import <Metal/Metal.h>

namespace husk { namespace metal {

class Context {
public:
	virtual ~Context() {}

	virtual id<MTLDevice> device() = 0;

	/* nil for an invalid handle */
	virtual id<MTLBuffer> buffer(Buffer handle) = 0;

	/* Encode on the stream, in order with its dispatches. */
	virtual bool encode(Stream stream, void (^body)(id<MTL4ComputeCommandEncoder>)) = 0;

	/* Submit the stream's work and wait until it completes. */
	virtual void finish_stream(Stream stream) = 0;

	virtual void residency_add(id<MTLAllocation> allocation) = 0;
	virtual void residency_remove(id<MTLAllocation> allocation) = 0;

	/* Release the allocation once the stream's submitted work completes;
	   the null stream waits for every stream. */
	virtual void retire(Stream stream, id<MTLAllocation> allocation) = 0;
};

} } /* namespace husk::metal */
