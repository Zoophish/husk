#ifndef HUSK_H
#define HUSK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Logging ---- */

typedef enum {
	HUSK_LOG_INFO,
	HUSK_LOG_ERROR
} husk_log_level;

typedef void (*husk_log_fn)(husk_log_level level, const char* message);

/* Default logs to stderr. Pass null to silence. */
void husk_set_log_callback(husk_log_fn fn);

/* ---- Handles ---- */

typedef struct { uint64_t id; } husk_kernel;
typedef struct { uint64_t id; } husk_buffer;

/* An in-order lane of kernel dispatches. Zero id is the default queue. */
typedef struct { uint64_t id; } husk_stream;

/* A point in a stream's work that other streams can wait on. */
typedef struct { uint64_t id; } husk_event;

typedef struct husk_runtime husk_runtime;
typedef struct husk_device husk_device;

typedef enum {
	HUSK_MEM_READ_ONLY,
	HUSK_MEM_WRITE_ONLY,
	HUSK_MEM_READ_WRITE
} husk_mem_flag;

/* ---- Devices ---- */

typedef enum {
	HUSK_DEVICE_GPU,
	HUSK_DEVICE_CPU,
	HUSK_DEVICE_OTHER
} husk_device_type;

typedef enum {
	HUSK_API_OPENCL,
	HUSK_API_METAL,
	HUSK_API_CUDA,
	HUSK_API_NATIVE,
	HUSK_API_ISPC
} husk_api;

typedef struct husk_device_info {
	char name[256];
	husk_api api;               /* the API this device is reached through */
	char vendor[64];
	char version[64];           /* backend version string */
	husk_device_type type;
	size_t global_mem_bytes;
	size_t max_alloc_bytes;     /* largest single buffer */
	size_t max_work_group_size;
	unsigned compute_units;
	bool can_compile_source;
	bool supports_il;           /* accepts a binary via husk_load_program_il */
	bool unified_memory;
	size_t sparse_chunk_bytes;  /* commit granularity of husk_reserve_buffer; 0 = unavailable. */
	size_t share_alignment;     /* required by husk_share_buffer; 0 if unavailable */
	int enum_index;             /* backend identity: index into the owning runtime's enumeration. */
} husk_device_info;

/* Entry point. Enumerates the devices of every backend compiled in.
   Devices do not reference their runtime after creation and may
   outlive it. */
husk_runtime* husk_create_runtime(void);
void husk_destroy_runtime(husk_runtime* runtime);

/* Compute devices visible to the backends. */
int husk_device_count(const husk_runtime* runtime);
husk_device_info husk_get_device_info(const husk_runtime* runtime, int index);

/* Create a device context. Returns null on failure; destroy the
   result with husk_destroy_device. */
husk_device* husk_create_device(husk_runtime* runtime, const husk_device_info* info);

/* First device of the preferred type, else the first available. */
husk_device* husk_create_default_device(husk_runtime* runtime, husk_device_type preferred);

void husk_destroy_device(husk_device* device);

husk_device_info husk_device_info_of(const husk_device* device);

/* Returns true if a submission has failed or timed out. The device then
   rejects all further calls. Create a new device to continue. */
bool husk_device_failed(const husk_device* device);

/* ---- Programs ---- */

/* Directory searched for <program>.cl sources and cached binaries;
   a relative path resolves against the module's directory. */
void husk_set_program_directory(husk_device* device, const char* path);

/* Compile a self-contained source string; no include resolution.
   Requires husk_device_info.can_compile_source. */
bool husk_compile_program(husk_device* device, const char* name, const char* source);

/* Build a program from a backend binary (SPIR-V, metallib, PTX).
   Requires husk_device_info.supports_il. */
bool husk_load_program_il(husk_device* device, const char* name,
                          const void* bytes, size_t size);

/* Repeated calls with the same names return the same handle;
   kernels live for the device's lifetime. */
husk_kernel husk_get_kernel(husk_device* device, const char* program, const char* kernel);

/* ---- Kernel arguments ----

   husk checks the type and size of each argument when you set it, and
   checks for missing arguments and released buffers at dispatch.
   Programs loaded from source strings or binaries have no type
   information, so husk only checks them for released buffers. */

/* By-value arg. */
bool husk_set_arg(husk_device* device, husk_kernel kernel,
                  unsigned arg_index, const void* data, size_t size);

/* Buffer arg: resolves the handle to a device pointer. */
bool husk_set_buffer_arg(husk_device* device, husk_kernel kernel,
                         unsigned arg_index, husk_buffer mem);

/* ---- Dispatch ---- */

/* global_work_offset may be null. A zero stream id dispatches on the
   default queue. */
bool husk_run_kernel(husk_device* device, husk_kernel kernel, unsigned work_dim,
                     const size_t* global_work_size,
                     const size_t* local_work_size,
                     const size_t* global_work_offset,
                     husk_stream stream);

/* Threadgroup counts (three uint32) read from args at offset on the
   device; backends without indirect dispatch launch max_global_work_size. */
bool husk_run_kernel_indirect(husk_device* device, husk_kernel kernel,
                              unsigned work_dim, husk_buffer args, size_t offset,
                              const size_t* max_global_work_size,
                              const size_t* local_work_size,
                              husk_stream stream);

size_t husk_kernel_max_local_size(husk_device* device, husk_kernel kernel);

/* ---- Profiling ---- */

/* Zone slots in the kernel profiling counter buffer (HUSK_PROFILE
   builds). Zone indices are the application's to assign. */
enum { HUSK_PROF_ZONE_COUNT = 64 };

/* One kernel dispatch timed by the device. Timestamps are nanoseconds
   on a per-device monotonic base. */
typedef struct husk_dispatch_record {
	const char* kernel;     /* "program::kernel", device-owned */
	uint64_t stream;        /* stream id; 0 = default */
	uint64_t sequence;      /* dispatch order across the device */
	size_t work_offset;     /* global work offset, dim 0 */
	size_t work_size;       /* work items, product of dims */
	uint64_t queue_ns;      /* enqueue-to-execution wait */
	uint64_t start_ns;      /* execution start */
	uint64_t end_ns;        /* end - start = execution time */
} husk_dispatch_record;

/* Time every subsequent dispatch on the device. False if the backend
   cannot time dispatches. */
bool husk_set_dispatch_profiling(husk_device* device, bool enabled);

/* Move completed records into out; returns the count. In-flight
   dispatches keep their records for a later drain. */
int husk_drain_dispatch_records(husk_device* device,
                                husk_dispatch_record* out, int capacity);

/* Read and zero the kernel zone counters (HUSK_PROF_ADD in kernel
   code). False when the build is not instrumented. */
bool husk_drain_profile_counters(husk_device* device, unsigned* out, int count);

/* ---- Streams ----

   Dispatches on one stream run in order. Across streams, and between
   streams and the transfer queue, only events and host waits order
   work. Blocking reads order against the default queue; a buffer
   written on another stream needs an event or a finish before it is
   read. */

husk_stream husk_create_stream(husk_device* device);
void husk_release_stream(husk_device* device, husk_stream stream);

/* Mark the completion point of the stream's work enqueued so far. */
husk_event husk_record_event(husk_device* device, husk_stream stream);

/* Hold the stream's later work until the event completes. Does not
   block the host. */
bool husk_wait_event(husk_device* device, husk_stream stream, husk_event event);

/* Non-blocking host query: has the event completed? */
bool husk_event_complete(husk_device* device, husk_event event);

void husk_release_event(husk_device* device, husk_event event);

/* Block until the stream's queued work has completed. */
void husk_finish_stream(husk_device* device, husk_stream stream);

/* ---- Buffers ---- */

/* Writes and copies run on a transfer queue: ordered among
   themselves, independent of kernel dispatch. A blocking call has
   completed, and its data is visible to later dispatches, when it
   returns. */

husk_buffer husk_create_buffer(husk_device* device, size_t size, husk_mem_flag flags);

/* Create and synchronously fill a buffer. */
husk_buffer husk_write_buffer(husk_device* device, const void* data,
                              size_t size, husk_mem_flag flags);

/* Creates a buffer from memory owned by the caller, without a copy.
   Requires a non-zero husk_device_info.share_alignment. The memory must
   outlive the buffer; husk_release_buffer waits for all work that uses
   it. */
husk_buffer husk_share_buffer(husk_device* device, void* data, size_t size, husk_mem_flag flags);

/* Returns a pointer to the contents of a buffer, or null if the host
   cannot access it. The caller must wait for work that uses the buffer
   before accessing the memory. */
void* husk_host_pointer(husk_device* device, husk_buffer mem);

/* Blocking read. */
void husk_read_buffer(husk_device* device, husk_buffer mem, void* data, size_t size);

/* Blocking write into an existing buffer at a byte offset. */
bool husk_update_buffer(husk_device* device, husk_buffer mem,
                        const void* data, size_t size, size_t offset);

/* Non-blocking write. The source memory must remain valid until the
   queue completes (husk_finish). */
bool husk_update_buffer_async(husk_device* device, husk_buffer mem,
                              const void* data, size_t size, size_t offset);

/* Asynchronous device-side copy, ordered against writes and other
   copies. husk_finish first when the source was produced by a
   kernel, and before reading the destination. */
bool husk_copy_buffer(husk_device* device, husk_buffer src, husk_buffer dst,
                      size_t size, size_t src_offset, size_t dst_offset);

/* Asynchronous device-side zero fill, ordered like a copy. */
bool husk_zero_buffer(husk_device* device, husk_buffer mem, size_t size, size_t offset);

/* Releases a buffer. The handle becomes invalid immediately. husk frees
   the memory after all submitted work has completed. */
void husk_release_buffer(husk_device* device, husk_buffer mem);

/* Total device memory held through this device, in bytes. */
size_t husk_total_allocated(const husk_device* device);

/* ---- Sparse buffers ---- */

husk_buffer husk_reserve_buffer(husk_device* device, size_t size, husk_mem_flag flags);
bool husk_commit_buffer(husk_device* device, husk_buffer mem, size_t offset, size_t size);
bool husk_decommit_buffer(husk_device* device, husk_buffer mem, size_t offset, size_t size);
size_t husk_committed_bytes(husk_device* device, husk_buffer mem);

/* ---- Queue ---- */

/* Submit queued device work without waiting for it. */
void husk_flush(husk_device* device);

/* Block until all queued device work has completed. */
void husk_finish(husk_device* device);

/* Block until queued transfers (writes, copies, fills) have
   completed, without waiting on kernel dispatches. Pairs with
   husk_update_buffer_async to batch many writes behind one wait. */
void husk_finish_transfers(husk_device* device);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HUSK_H */
