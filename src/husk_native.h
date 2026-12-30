#pragma once
/* Interface of the native backend for extensions (src/ext).
   BackendDevice::native() returns it for devices whose info().api is
   Api::NATIVE. */

#include "husk/husk.hpp"

namespace husk { namespace native {

class Context {
public:
	virtual ~Context() {}

	/* Returns a pointer to [offset, offset + size) in a buffer. Logs an
	   error naming the operation and returns null if the handle or range
	   is invalid. */
	virtual unsigned char* bytes(Buffer mem, size_t offset, size_t size, const char* operation) = 0;
};

} } /* namespace husk::native */
