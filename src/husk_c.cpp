#include "husk/husk.h"
#include "husk/husk.hpp"

#include <cstring>

static husk::Runtime* cpp(husk_runtime* r) { return (husk::Runtime*)r; }
static const husk::Runtime* cpp(const husk_runtime* r) { return (const husk::Runtime*)r; }
static husk::Device* cpp(husk_device* d) { return (husk::Device*)d; }
static const husk::Device* cpp(const husk_device* d) { return (const husk::Device*)d; }

static husk::Kernel cpp(husk_kernel k) { return { k.id }; }
static husk::Buffer cpp(husk_buffer b) { return { b.id }; }
static husk::Stream cpp(husk_stream s) { return { s.id }; }
static husk::Event  cpp(husk_event e)  { return { e.id }; }

/* ---- Logging ---- */

static husk_log_fn g_c_log = nullptr;

static void log_shim(husk::LogLevel level, const char* message)
{
	g_c_log(level == husk::LogLevel::ERROR ? HUSK_LOG_ERROR : HUSK_LOG_INFO, message);
}

void husk_set_log_callback(husk_log_fn fn)
{
	g_c_log = fn;
	husk::set_log_callback(fn ? log_shim : nullptr);
}

/* ---- Devices ---- */

static husk_device_info to_c(const husk::DeviceInfo& in)
{
	husk_device_info out = {};
	memcpy(out.name, in.name, sizeof(out.name));
	memcpy(out.vendor, in.vendor, sizeof(out.vendor));
	memcpy(out.version, in.version, sizeof(out.version));
	out.api = in.api == husk::Api::METAL ? HUSK_API_METAL :
	          in.api == husk::Api::CUDA ? HUSK_API_CUDA :
	          in.api == husk::Api::NATIVE ? HUSK_API_NATIVE :
	          in.api == husk::Api::ISPC ? HUSK_API_ISPC : HUSK_API_OPENCL;
	out.type = in.type == husk::DeviceType::GPU ? HUSK_DEVICE_GPU :
	           in.type == husk::DeviceType::CPU ? HUSK_DEVICE_CPU : HUSK_DEVICE_OTHER;
	out.global_mem_bytes = in.global_mem_bytes;
	out.max_alloc_bytes = in.max_alloc_bytes;
	out.max_work_group_size = in.max_work_group_size;
	out.compute_units = in.compute_units;
	out.can_compile_source = in.can_compile_source;
	out.supports_il = in.supports_il;
	out.unified_memory = in.unified_memory;
	out.sparse_chunk_bytes = in.sparse_chunk_bytes;
	out.share_alignment = in.share_alignment;
	out.enum_index = in.enum_index;
	return out;
}

husk_runtime* husk_create_runtime(void)
{
	return (husk_runtime*)new husk::Runtime();
}

void husk_destroy_runtime(husk_runtime* runtime)
{
	delete cpp(runtime);
}

int husk_device_count(const husk_runtime* runtime)
{
	return cpp(runtime)->device_count();
}

husk_device_info husk_get_device_info(const husk_runtime* runtime, int index)
{
	return to_c(cpp(runtime)->device(index));
}

husk_device* husk_create_device(husk_runtime* runtime, const husk_device_info* info)
{
	/* create_device identifies the device by enum_index */
	husk::DeviceInfo lookup;
	lookup.enum_index = info->enum_index;
	return (husk_device*)cpp(runtime)->create_device(lookup);
}

husk_device* husk_create_default_device(husk_runtime* runtime, husk_device_type preferred)
{
	const husk::DeviceType type =
		preferred == HUSK_DEVICE_GPU ? husk::DeviceType::GPU :
		preferred == HUSK_DEVICE_CPU ? husk::DeviceType::CPU : husk::DeviceType::OTHER;
	return (husk_device*)cpp(runtime)->create_default_device(type);
}

void husk_destroy_device(husk_device* device)
{
	delete cpp(device);
}

husk_device_info husk_device_info_of(const husk_device* device)
{
	return to_c(cpp(device)->info());
}

bool husk_device_failed(const husk_device* device)
{
	return cpp(device)->failed();
}

/* ---- Programs ---- */

void husk_set_program_directory(husk_device* device, const char* path)
{
	cpp(device)->set_program_directory(path);
}

bool husk_compile_program(husk_device* device, const char* name, const char* source)
{
	return cpp(device)->compile_program(name, source);
}

bool husk_load_program_il(husk_device* device, const char* name,
                          const void* bytes, size_t size)
{
	return cpp(device)->load_program_il(name, bytes, size);
}

husk_kernel husk_get_kernel(husk_device* device, const char* program, const char* kernel)
{
	return { cpp(device)->get_kernel(program, kernel).id };
}

/* ---- Kernel arguments ---- */

bool husk_set_arg(husk_device* device, husk_kernel kernel,
                  unsigned arg_index, const void* data, size_t size)
{
	return cpp(device)->set_kernel_arg(cpp(kernel), arg_index, data, size);
}

bool husk_set_buffer_arg(husk_device* device, husk_kernel kernel,
                         unsigned arg_index, husk_buffer mem)
{
	return cpp(device)->set_mem_arg(cpp(kernel), arg_index, cpp(mem));
}

/* ---- Dispatch ---- */

bool husk_run_kernel(husk_device* device, husk_kernel kernel, unsigned work_dim,
                     const size_t* global_work_size,
                     const size_t* local_work_size,
                     const size_t* global_work_offset,
                     husk_stream stream)
{
	return cpp(device)->run_kernel(cpp(kernel), work_dim,
		global_work_size, local_work_size, global_work_offset, cpp(stream));
}

/* ---- Profiling ---- */

bool husk_run_kernel_indirect(husk_device* device, husk_kernel kernel,
                              unsigned work_dim, husk_buffer args, size_t offset,
                              const size_t* max_global_work_size,
                              const size_t* local_work_size,
                              husk_stream stream)
{
	return cpp(device)->run_kernel_indirect(cpp(kernel), work_dim, cpp(args),
		offset, max_global_work_size, local_work_size, cpp(stream));
}

size_t husk_kernel_max_local_size(husk_device* device, husk_kernel kernel)
{
	return cpp(device)->kernel_max_local_size(cpp(kernel));
}

bool husk_set_dispatch_profiling(husk_device* device, bool enabled)
{
	return cpp(device)->set_dispatch_profiling(enabled);
}

int husk_drain_dispatch_records(husk_device* device,
                                husk_dispatch_record* out, int capacity)
{
	static_assert(sizeof(husk_dispatch_record) == sizeof(husk::DispatchRecord),
		"C dispatch record must match the C++ layout");
	return cpp(device)->drain_dispatch_records(
		(husk::DispatchRecord*)out, capacity);
}

bool husk_drain_profile_counters(husk_device* device, unsigned* out, int count)
{
	return cpp(device)->drain_profile_counters(out, count);
}

/* ---- Streams ---- */

husk_stream husk_create_stream(husk_device* device)
{
	return { cpp(device)->create_stream().id };
}

void husk_release_stream(husk_device* device, husk_stream stream)
{
	cpp(device)->release_stream(cpp(stream));
}

husk_event husk_record_event(husk_device* device, husk_stream stream)
{
	return { cpp(device)->record_event(cpp(stream)).id };
}

bool husk_wait_event(husk_device* device, husk_stream stream, husk_event event)
{
	return cpp(device)->wait_event(cpp(stream), cpp(event));
}

bool husk_event_complete(husk_device* device, husk_event event)
{
	return cpp(device)->event_complete(cpp(event));
}

void husk_release_event(husk_device* device, husk_event event)
{
	cpp(device)->release_event(cpp(event));
}

void husk_finish_stream(husk_device* device, husk_stream stream)
{
	cpp(device)->finish(cpp(stream));
}

/* ---- Buffers ---- */

static husk::MemFlag to_cpp(husk_mem_flag flags)
{
	return flags == HUSK_MEM_READ_ONLY ? husk::MemFlag::READ_ONLY :
	       flags == HUSK_MEM_WRITE_ONLY ? husk::MemFlag::WRITE_ONLY : husk::MemFlag::READ_WRITE;
}

husk_buffer husk_create_buffer(husk_device* device, size_t size, husk_mem_flag flags)
{
	return { cpp(device)->create_buffer(size, to_cpp(flags)).id };
}

husk_buffer husk_write_buffer(husk_device* device, const void* data,
                              size_t size, husk_mem_flag flags)
{
	return { cpp(device)->write_buffer(data, size, to_cpp(flags)).id };
}

husk_buffer husk_share_buffer(husk_device* device, void* data, size_t size, husk_mem_flag flags)
{
	return { cpp(device)->share_buffer(data, size, to_cpp(flags)).id };
}

void* husk_host_pointer(husk_device* device, husk_buffer mem)
{
	return cpp(device)->host_pointer(cpp(mem));
}

void husk_read_buffer(husk_device* device, husk_buffer mem, void* data, size_t size)
{
	cpp(device)->read_buffer(cpp(mem), data, size);
}

bool husk_update_buffer(husk_device* device, husk_buffer mem,
                        const void* data, size_t size, size_t offset)
{
	return cpp(device)->update_buffer(cpp(mem), data, size, offset);
}

bool husk_update_buffer_async(husk_device* device, husk_buffer mem,
                              const void* data, size_t size, size_t offset)
{
	return cpp(device)->update_buffer_async(cpp(mem), data, size, offset);
}

bool husk_copy_buffer(husk_device* device, husk_buffer src, husk_buffer dst,
                      size_t size, size_t src_offset, size_t dst_offset)
{
	return cpp(device)->copy_buffer(cpp(src), cpp(dst), size, src_offset, dst_offset);
}

bool husk_zero_buffer(husk_device* device, husk_buffer mem, size_t size, size_t offset)
{
	return cpp(device)->zero_buffer(cpp(mem), size, offset);
}

void husk_release_buffer(husk_device* device, husk_buffer mem)
{
	cpp(device)->release_buffer(cpp(mem));
}

size_t husk_total_allocated(const husk_device* device)
{
	return cpp(device)->total_allocated();
}

husk_buffer husk_reserve_buffer(husk_device* device, size_t size, husk_mem_flag flags)
{
	return { cpp(device)->reserve_buffer(size, to_cpp(flags)).id };
}

bool husk_commit_buffer(husk_device* device, husk_buffer mem, size_t offset, size_t size)
{
	return cpp(device)->commit_buffer(cpp(mem), offset, size);
}

bool husk_decommit_buffer(husk_device* device, husk_buffer mem, size_t offset, size_t size)
{
	return cpp(device)->decommit_buffer(cpp(mem), offset, size);
}

size_t husk_committed_bytes(husk_device* device, husk_buffer mem)
{
	return cpp(device)->committed_bytes(cpp(mem));
}

/* ---- Queue ---- */

void husk_flush(husk_device* device)
{
	cpp(device)->flush();
}

void husk_finish(husk_device* device)
{
	cpp(device)->finish();
}

void husk_finish_transfers(husk_device* device)
{
	cpp(device)->finish_transfers();
}
