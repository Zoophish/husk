#pragma once
#include "husk/husk.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace husk {

/* the log callback lives in husk_api.cpp */
void log_info(const char* fmt, ...);
void log_error(const char* fmt, ...);

std::string read_file_string(const std::string& path);

bool file_is_current(const std::string& path, const std::string& relative_to);

/* Directory of the module husk's code is linked into (the host
   executable or shared library). Relative program directories resolve
   against it. */
std::string module_directory();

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
	virtual void read_buffer(Buffer mem, void* data, size_t size) = 0;
	virtual bool update_buffer(Buffer mem, const void* data, size_t size, size_t offset) = 0;
	virtual bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) = 0;
	virtual bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                         size_t src_offset, size_t dst_offset) = 0;
	virtual bool zero_buffer(Buffer mem, size_t size, size_t offset) = 0;
	virtual void release_buffer(Buffer mem) = 0;
	virtual size_t total_allocated() const = 0;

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

private:
	std::vector<std::pair<std::string, Extension*>> m_extensions;
};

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

} /* namespace husk */
