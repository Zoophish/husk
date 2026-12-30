#pragma once
#include "husk/husk.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace husk {

/* the log callback lives in husk_api.cpp */
void log_info(const char* fmt, ...);
void log_error(const char* fmt, ...);

std::string read_file_string(const std::string& path);

bool file_is_current(const std::string& path, const std::string& relative_to);

/* Logs the start of a compile, and its duration if it takes longer than
   a second. */
class CompileTimer {
public:
	CompileTimer(const char* what, const std::string& name) : m_what(what), m_name(name)
	{
		log_info("compiling %s %s", m_what, m_name.c_str());
	}
	~CompileTimer()
	{
		const std::chrono::duration<double> taken = std::chrono::steady_clock::now() - m_start;
		if (taken.count() > 1.0)
			log_info("compiling %s %s took %.1f s", m_what, m_name.c_str(), taken.count());
	}

private:
	const char* m_what;
	std::string m_name;
	std::chrono::steady_clock::time_point m_start = std::chrono::steady_clock::now();
};

/* True if HUSK_VALIDATE=1. Backends then enable their platform's
   validation. */
bool validating();

/* Set by the first failure that leaves a device's work in an unknown
   state: a fault, a hang or a lost device. The device then refuses
   further work. Completion handlers hold a reference because they can
   run after the device is released. */
class Fault {
public:
	void raise(const std::string& reason)
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		if (m_raised)
			return;
		m_reason = reason;
		m_raised = true;
	}

	bool raised() const { return m_raised; }

	std::string reason() const
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		return m_reason;
	}

private:
	mutable std::mutex m_mutex;
	std::atomic<bool> m_raised{false};
	std::string m_reason;
};

/* A kernel argument, as the kernel tool lists it at the end of a
   translation (tools/frontend/kernel_args.cpp). */
struct KernelArg {
	std::string name;
	std::string type;        /* the element type of a buffer */
	bool is_buffer = false;
	size_t size = 0;         /* in bytes; one element of a buffer */
	size_t align = 0;
};

/* Arguments by kernel name. */
typedef std::unordered_map<std::string, std::vector<KernelArg>> KernelArgs;

/* Empty for a source without argument lists. */
KernelArgs read_kernel_args(const std::string& translation);

/* Per-device state of an optional extension (husk_rt.hpp), released
   with the device. */
class Extension {
public:
	virtual ~Extension() {}
};

class BackendDevice {
public:
	virtual ~BackendDevice() { release_extensions(); }

	virtual const DeviceInfo& info() const = 0;

	/* After a fault, Device rejects new work and waits return
	   immediately. */
	const std::shared_ptr<Fault>& fault() const { return m_fault; }

	/* The backend's context for extensions, typed by info().api
	   (husk_metal.h for Metal); null where a backend offers none. */
	virtual void* native() { return nullptr; }

	Extension* extension(const char* name)
	{
		for (auto& entry : m_extensions)
			if (entry.first == name)
				return entry.second;
		return nullptr;
	}

	void add_extension(const char* name, Extension* extension)
	{
		m_extensions.emplace_back(name, extension);
	}

	void release_extensions()
	{
		for (auto& entry : m_extensions)
			delete entry.second;
		m_extensions.clear();
	}

	virtual void set_program_directory(const char* path) = 0;
	virtual bool compile_program(const char* name, const char* source) = 0;
	virtual bool load_program_il(const char* name, const void* bytes, size_t size) = 0;
	virtual bool has_program(const char* name) = 0;
	virtual bool ensure_program(const ProgramDesc& program) = 0;
	virtual bool load_program_from_directory(const char* name) = 0;

	/* Null for a kernel whose program has no argument lists. */
	const std::vector<KernelArg>* kernel_args(const std::string& program, const std::string& kernel) const
	{
		const auto it = m_kernel_args.find(program);
		if (it == m_kernel_args.end())
			return nullptr;
		const auto args = it->second.find(kernel);
		return args == it->second.end() ? nullptr : &args->second;
	}

	virtual Kernel get_kernel(const char* program, const char* kernel) = 0;
	virtual bool set_kernel_arg(Kernel kernel, unsigned arg_index, const void* data,
	                            size_t size, size_t align) = 0;
	virtual bool set_mem_arg(Kernel kernel, unsigned& arg_index, Buffer mem) = 0;
	virtual bool run_kernel(Kernel kernel, unsigned work_dim,
	                        const size_t* global_work_size,
	                        const size_t* local_work_size,
	                        const size_t* global_work_offset,
	                        Stream stream) = 0;
	/* Threadgroup counts (three uint32) read from args at offset; a
	   backend without indirect dispatch launches max_global_work_size
	   and lets the runtime pick the local size. */
	virtual bool run_kernel_indirect(Kernel kernel, unsigned work_dim,
	                                 Buffer args, size_t offset,
	                                 const size_t* max_global_work_size,
	                                 const size_t* local_work_size,
	                                 Stream stream)
	{
		(void)args; (void)offset; (void)local_work_size;
		return run_kernel(kernel, work_dim, max_global_work_size,
		                  nullptr, nullptr, stream);
	}
	virtual size_t kernel_max_local_size(Kernel kernel) = 0;

	/* Optional: defaults report dispatch profiling unsupported. */
	virtual bool set_dispatch_profiling(bool enabled) { (void)enabled; return false; }
	virtual int drain_dispatch_records(DispatchRecord* out, int capacity)
	{ (void)out; (void)capacity; return 0; }
	virtual bool drain_profile_counters(unsigned* out, int count)
	{ (void)out; (void)count; return false; }

	virtual Stream create_stream() = 0;
	virtual void release_stream(Stream stream) = 0;
	virtual Event record_event(Stream stream) = 0;
	virtual bool wait_event(Stream stream, Event event) = 0;
	virtual bool event_complete(Event event) = 0;
	virtual void release_event(Event event) = 0;
	virtual void finish_stream(Stream stream) = 0;

	virtual Buffer create_buffer(size_t size, MemFlag flags) = 0;
	virtual Buffer write_buffer(const void* data, size_t size, MemFlag flags) = 0;
	/* Optional. Only called for devices with a share_alignment, after
	   checking data and size against it. release_buffer waits until the
	   device has finished with the memory. */
	virtual Buffer share_buffer(void* data, size_t size, MemFlag flags)
	{ (void)data; (void)size; (void)flags; return {}; }
	/* Null if the host cannot access the memory. */
	virtual void* host_pointer(Buffer mem) { (void)mem; return nullptr; }
	virtual void read_buffer(Buffer mem, void* data, size_t size) = 0;
	virtual bool update_buffer(Buffer mem, const void* data, size_t size, size_t offset) = 0;
	virtual bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) = 0;
	virtual bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                         size_t src_offset, size_t dst_offset) = 0;
	virtual bool zero_buffer(Buffer mem, size_t size, size_t offset) = 0;
	/* Frees the memory once submitted work has finished with it. */
	virtual void release_buffer(Buffer mem) = 0;
	virtual size_t total_allocated() const = 0;

	/* Returns 0 for an invalid handle, without logging an error. */
	virtual size_t buffer_size(Buffer mem) = 0;

	/* Optional: defaults report sparse buffers unavailable. */
	virtual Buffer reserve_buffer(size_t size, MemFlag flags)
	{ (void)size; (void)flags; log_error("reserve_buffer: unsupported on this device"); return {}; }
	virtual bool commit_buffer(Buffer mem, size_t offset, size_t size)
	{ (void)mem; (void)offset; (void)size; return false; }
	virtual bool decommit_buffer(Buffer mem, size_t offset, size_t size)
	{ (void)mem; (void)offset; (void)size; return false; }
	virtual size_t committed_bytes(Buffer mem) { (void)mem; return 0; }

	virtual void flush() = 0;
	virtual void finish() = 0;
	virtual void finish_transfers() = 0;

protected:
	/* Whether the program's entries carry the injected parameter. */
	bool takes_zone_counters(const std::string& program) const
	{
		return m_injected_programs.count(program) != 0;
	}

	/* Backends call this with the translation of each program they load. */
	void note_translation(const std::string& program, const std::string& translation)
	{
		m_kernel_args[program] = read_kernel_args(translation);
		if (translation.find("__husk_prof") != std::string::npos)
			m_injected_programs.insert(program);
		else
			m_injected_programs.erase(program);
	}

private:
	const std::shared_ptr<Fault> m_fault = std::make_shared<Fault>();
	std::vector<std::pair<std::string, Extension*>> m_extensions;
	std::unordered_map<std::string, KernelArgs> m_kernel_args;
	std::unordered_set<std::string> m_injected_programs;
};

/* Whether the kernel tool translated this source with FAST_MATH. */
inline bool source_has_fast_math(const std::string& source)
{
	return source.find("#define HUSK_FAST_MATH 1\n") != std::string::npos;
}

BackendDevice* device_backend(Device& device);


#ifdef HUSK_HAVE_OPENCL
void opencl_enumerate(std::vector<DeviceInfo>& infos);
BackendDevice* opencl_create_device(int index);
#endif
#ifdef HUSK_HAVE_METAL
void metal_enumerate(std::vector<DeviceInfo>& infos);
BackendDevice* metal_create_device(int index);
#endif
#ifdef HUSK_HAVE_CUDA
void cuda_enumerate(std::vector<DeviceInfo>& infos);
BackendDevice* cuda_create_device(int index);
#endif
#ifdef HUSK_HAVE_NATIVE
void native_enumerate(std::vector<DeviceInfo>& infos);
BackendDevice* native_create_device(int index);
#endif
#ifdef HUSK_HAVE_ISPC
void ispc_enumerate(std::vector<DeviceInfo>& infos);
BackendDevice* ispc_create_device(int index);
#endif

} /* namespace husk */
