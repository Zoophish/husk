#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700   /* ucontext */
#define _DARWIN_C_SOURCE
#endif

#include "platform.h"

#include <cstdint>
#include <filesystem>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
/* macOS deprecates ucontext without a replacement */
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace husk { namespace platform {

#ifdef _WIN32

/* ---- Shared libraries ---- */

const char* const LIBRARY_EXTENSION = ".dll";

void* load_library(const char* path)
{
	return (void*)LoadLibraryA(path);
}

void* library_symbol(void* library, const char* name)
{
	return (void*)GetProcAddress((HMODULE)library, name);
}

std::string module_directory()
{
	HMODULE module = nullptr;
	GetModuleHandleExA(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
		GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		(LPCSTR)&module_directory, &module);
	char path[MAX_PATH] = {};
	GetModuleFileNameA(module, path, sizeof(path));
	return std::filesystem::path(path).parent_path().string();
}

/* ---- Memory ---- */

size_t physical_memory()
{
	MEMORYSTATUSEX status = {};
	status.dwLength = sizeof(status);
	GlobalMemoryStatusEx(&status);
	return (size_t)status.ullTotalPhys;
}

size_t page_size()
{
	SYSTEM_INFO info = {};
	GetSystemInfo(&info);
	return info.dwPageSize;
}

void* map_pages(size_t size)
{
	return VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

void unmap_pages(void* memory, size_t size)
{
	(void)size;
	VirtualFree(memory, 0, MEM_RELEASE);
}

void protect_pages(void* memory, size_t size)
{
	DWORD previous;
	VirtualProtect(memory, size, PAGE_NOACCESS, &previous);
}

/* ---- Fibers ---- */

class Fiber::Imp {
public:
	Function function;
	void* data;
	void* inside = nullptr;
	void* outside = nullptr;

	static void CALLBACK enter(void* self) { ((Imp*)self)->function(((Imp*)self)->data); }
};

Fiber::Fiber(Function function, void* data, size_t stack_size) : imp(new Imp())
{
	imp->function = function;
	imp->data = data;
	imp->inside = CreateFiberEx(0, stack_size, 0, &Imp::enter, imp.get());
}

Fiber::~Fiber()
{
	DeleteFiber(imp->inside);
}

void Fiber::resume()
{
	if (!IsThreadAFiber())
		ConvertThreadToFiber(nullptr);
	imp->outside = GetCurrentFiber();
	SwitchToFiber(imp->inside);
}

void Fiber::yield()
{
	SwitchToFiber(imp->outside);
}

#else /* POSIX */

/* ---- Shared libraries ---- */

#ifdef __APPLE__
const char* const LIBRARY_EXTENSION = ".dylib";
#else
const char* const LIBRARY_EXTENSION = ".so";
#endif

void* load_library(const char* path)
{
	return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}

void* library_symbol(void* library, const char* name)
{
	return dlsym(library, name);
}

std::string module_directory()
{
	Dl_info info = {};
	dladdr((void*)&module_directory, &info);
	if (!info.dli_fname) return "";
	return std::filesystem::path(info.dli_fname).parent_path().string();
}

/* ---- Memory ---- */

size_t physical_memory()
{
	return (size_t)sysconf(_SC_PHYS_PAGES) * page_size();
}

size_t page_size()
{
	return (size_t)sysconf(_SC_PAGESIZE);
}

void* map_pages(size_t size)
{
	void* memory = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
	return memory == MAP_FAILED ? nullptr : memory;
}

void unmap_pages(void* memory, size_t size)
{
	munmap(memory, size);
}

void protect_pages(void* memory, size_t size)
{
	mprotect(memory, size, PROT_NONE);
}

/* ---- Fibers ---- */

class Fiber::Imp {
public:
	Function function;
	void* data;
	void* memory = nullptr;
	size_t size = 0;
	ucontext_t inside;
	ucontext_t outside;

	/* makecontext only passes ints */
	static void enter(unsigned high, unsigned low)
	{
		Imp* self = (Imp*)(uintptr_t)((uint64_t)high << 32 | low);
		self->function(self->data);
	}
};

Fiber::Fiber(Function function, void* data, size_t stack_size) : imp(new Imp())
{
	imp->function = function;
	imp->data = data;

	/* the first page is a guard page that detects stack overflow */
	const size_t guard = page_size();
	imp->size = (stack_size + guard - 1) / guard * guard + guard;
	imp->memory = map_pages(imp->size);
	protect_pages(imp->memory, guard);

	getcontext(&imp->inside);
	imp->inside.uc_stack.ss_sp = (char*)imp->memory + guard;
	imp->inside.uc_stack.ss_size = imp->size - guard;
	imp->inside.uc_link = nullptr;
	const uint64_t self = (uint64_t)(uintptr_t)imp.get();
	makecontext(&imp->inside, (void (*)())&Imp::enter, 2,
		(unsigned)(self >> 32), (unsigned)self);
}

Fiber::~Fiber()
{
	unmap_pages(imp->memory, imp->size);
}

void Fiber::resume()
{
	swapcontext(&imp->outside, &imp->inside);
}

void Fiber::yield()
{
	swapcontext(&imp->inside, &imp->outside);
}

#endif

} } /* namespace husk::platform */
