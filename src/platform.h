#pragma once
/* Operating system services. */

#include <cstddef>
#include <memory>
#include <string>

namespace husk { namespace platform {

/* ---- Shared libraries ---- */

/* File name extension of a shared library, including the dot. */
extern const char* const LIBRARY_EXTENSION;

/* Return null on failure. */
void* load_library(const char* path);
void* library_symbol(void* library, const char* name);

/* Directory of the executable or shared library that contains husk. */
std::string module_directory();

/* ---- Memory ---- */

size_t physical_memory();
size_t page_size();

/* Allocates zeroed pages. size must be a multiple of page_size().
   Returns null on failure. */
void* map_pages(size_t size);
void unmap_pages(void* memory, size_t size);

/* Makes pages inaccessible. */
void protect_pages(void* memory, size_t size);

/* ---- Fibers ---- */

/* A function with its own stack. Only the thread that created a fiber
   may switch to it. */
class Fiber {
public:
	typedef void (*Function)(void* data);

	Fiber(Function function, void* data, size_t stack_size);
	~Fiber();
	Fiber(const Fiber&) = delete;
	Fiber& operator=(const Fiber&) = delete;

	/* Runs the function until it calls yield(). */
	void resume();

	/* Returns from the function to the caller of resume(). */
	void yield();

private:
	class Imp;
	std::unique_ptr<Imp> imp;
};

} } /* namespace husk::platform */
