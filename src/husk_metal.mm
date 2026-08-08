/* Metal backend. Compiled as Objective-C++ with ARC. */

#include "backend.h"

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace husk {

#define HUSK_INFO(...)  log_info(__VA_ARGS__)
#define HUSK_ERROR(...) log_error(__VA_ARGS__)

/* ---- Enumeration ---- */

namespace {

struct EnumeratedDevices {
	std::vector<DeviceInfo> infos;
	std::vector<id<MTLDevice>> devices;
};

static EnumeratedDevices& enumerated()
{
	static EnumeratedDevices cache = [] {
		EnumeratedDevices found;
		@autoreleasepool {
		NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
		for (id<MTLDevice> device in all) {
			DeviceInfo info;
			info.api = Api::METAL;
			info.enum_index = (int)found.devices.size();
			snprintf(info.name, sizeof(info.name), "%s", device.name.UTF8String);
			snprintf(info.vendor, sizeof(info.vendor), "Apple");
			snprintf(info.version, sizeof(info.version), "Metal");
			info.type = DeviceType::GPU;
			info.global_mem_bytes = (size_t)device.recommendedMaxWorkingSetSize;
			info.max_alloc_bytes = (size_t)device.maxBufferLength;
			info.max_work_group_size = (size_t)device.maxThreadsPerThreadgroup.width;
			info.compute_units = 0;  /* not exposed by Metal */
			info.can_compile_source = true;
			info.supports_il = true;  /* metallib via load_program_il */
			info.unified_memory = device.hasUnifiedMemory;

			found.infos.push_back(info);
			found.devices.push_back(device);
		}
		}
		return found;
	}();
	return cache;
}

} /* anonymous namespace */

void metal_enumerate(std::vector<DeviceInfo>& infos)
{
	for (const DeviceInfo& info : enumerated().infos)
		infos.push_back(info);
}

/* ---- Device ---- */

namespace {

struct DeviceMemRecord {
	id<MTLBuffer> buffer;
	size_t size;
	uint32_t generation;
};

/* Metal binds arguments on the encoder per dispatch, so set_* calls
   stage them on the kernel and run_kernel replays them. */
struct StagedArg {
	unsigned index;
	id<MTLBuffer> buffer;             /* set for buffer args */
	std::vector<unsigned char> bytes; /* set for by-value args */
	size_t align = 0;                 /* host type alignment; 0 = from size */
};

struct KernelRecord {
	id<MTLComputePipelineState> pipeline;
	std::vector<StagedArg> args;
	std::string name;
	bool zone_counters = false;  /* entry carries the injected parameter */
};

/* Streams share the device's one queue; each carries a shared event
   signalled after every dispatch, so cross-stream ordering and host
   polling work by value comparison without driver hazard tracking. */
struct StreamState {
	id<MTLSharedEvent> event = nil;   /* created on first dispatch */
	uint64_t counter = 0;             /* last signalled value */
	std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> pending_waits;
	uint32_t generation = 0;
	bool alive = false;
};

struct EventRecord {
	id<MTLSharedEvent> event = nil;   /* nil = trivially complete */
	uint64_t value = 0;
	uint32_t generation = 0;
	bool alive = false;
};

/* A profiled dispatch awaiting drain; times read once the cb completes. */
struct PendingDispatch {
	id<MTLCommandBuffer> cb;
	const char* kernel;
	uint64_t stream;
	uint64_t sequence;
	size_t work_offset;
	size_t work_size;
};

/* A faulted command buffer (GPU watchdog kill, page fault) never runs
   the signals encoded after its work — and a wedged queue never
   terminates its buffers at all — so an unbounded wait freezes the
   host on device errors that should be recoverable. Nothing legitimate
   outlives the OS watchdog, so past the deadline the work is dead:
   force the event, which also releases any device-side waiters, and
   leave the fault report to the command buffer's completion handler. */
#define HUSK_STREAM_WAIT_MS 10000

static void wait_stream(StreamState& s)
{
	if (!s.event || s.event.signaledValue >= s.counter)
		return;

	bool signalled;
	if (@available(macOS 12.0, *)) {
		signalled = [s.event waitUntilSignaledValue:s.counter
		                     timeoutMS:HUSK_STREAM_WAIT_MS];
	} else {
		for (int i = 0; i < HUSK_STREAM_WAIT_MS * 10
		     && s.event.signaledValue < s.counter; ++i)
			usleep(100);
		signalled = s.event.signaledValue >= s.counter;
	}
	if (!signalled) {
		HUSK_ERROR("stream wait: device work did not complete within %d ms "
			"(faulted or wedged queue) — forcing the event",
			HUSK_STREAM_WAIT_MS);
		s.event.signaledValue = s.counter;
	}
}

/* HUSK_GPU_LOG=1 logs per-dispatch GPU execution and queue times, and
   host waits — separates a slow kernel from a stalled queue. */
static bool gpu_log_enabled()
{
	static const bool enabled = getenv("HUSK_GPU_LOG") != nullptr;
	return enabled;
}

class MetalDevice final : public BackendDevice {
public:
	DeviceInfo device_info;
	id<MTLDevice> m_device = nil;
	/* One queue for everything. Host writes are memcpys into shared
	   memory and never queue, so a separate transfer queue would only
	   carry the occasional blit copy — and cross-queue hazards against
	   the compute queue stall for seconds inside processes that run
	   their own Metal work alongside husk's. */
	id<MTLCommandQueue> m_queue = nil;
	id<MTLCommandBuffer> m_last_transfer = nil;

	std::string m_program_dir;

	std::unordered_map<std::string, id<MTLLibrary>> m_programs;
	std::unordered_set<std::string> m_injected_programs;
	id<MTLBuffer> m_zone_counters = nil;

	std::vector<KernelRecord> m_kernels;                  /* id = index + 1 */
	std::deque<std::string> m_kernel_names;               /* records point into it */
	std::unordered_map<std::string, uint64_t> m_kernel_ids;

	/* Dispatch profiling. */
	bool m_profiling = false;
	uint64_t m_prof_sequence = 0;
	double m_prof_base = 0.0;
	std::deque<PendingDispatch> m_pending;
	bool m_prof_drop_logged = false;
	static constexpr size_t PROF_PENDING_CAP = 16384;

	std::vector<DeviceMemRecord> m_mems;
	std::vector<uint32_t> m_free_mem_slots;
	size_t m_total_allocated = 0;

	StreamState m_default_stream;
	std::vector<StreamState> m_streams;
	std::vector<uint32_t> m_free_stream_slots;
	std::vector<EventRecord> m_events;
	std::vector<uint32_t> m_free_event_slots;

	bool initialize(id<MTLDevice> device)
	{
		m_device = device;
		m_queue = [device newCommandQueue];
		if (!m_queue) {
			HUSK_ERROR("failed to create Metal command queue");
			return false;
		}
#ifdef HUSK_PROFILE
		m_zone_counters = [device newBufferWithLength:PROF_ZONE_COUNT * sizeof(unsigned)
			options:MTLResourceStorageModeShared];
		if (!m_zone_counters) {
			HUSK_ERROR("failed to create zone counter buffer");
			return false;
		}
		memset(m_zone_counters.contents, 0, PROF_ZONE_COUNT * sizeof(unsigned));
#endif
		return true;
	}

	void cleanup()
	{
		m_pending.clear();
		m_default_stream = {};
		m_streams.clear();
		m_free_stream_slots.clear();
		m_events.clear();
		m_free_event_slots.clear();
		m_mems.clear();
		m_free_mem_slots.clear();
		m_total_allocated = 0;
		m_kernels.clear();
		m_kernel_ids.clear();
		m_programs.clear();
		m_injected_programs.clear();
		m_zone_counters = nil;
		m_last_transfer = nil;
		m_queue = nil;
		m_device = nil;
	}

	/* ---- Program loading ---- */

	/* Compiles Metal Shading Language as given; translation from the
	   kernel dialect happens at build time (tools/kernel_tool). */
	id<MTLLibrary> build_source(const std::string& source)
	{
		@autoreleasepool {
		NSError* error = nil;
		MTLCompileOptions* options = [MTLCompileOptions new];
		/* Match OpenCL's compilation: husk passes it no fast-math flag,
		   so IEEE semantics hold there — kernels with convergence loops
		   rely on honest NaN and epsilon behaviour. */
		if (@available(macOS 15.0, *))
			options.mathMode = MTLMathModeSafe;
		id<MTLLibrary> library = [m_device
			newLibraryWithSource:@(source.c_str())
			options:options
			error:&error];
		if (!library) {
			HUSK_ERROR("kernel compile failed:\n%s",
				error ? error.localizedDescription.UTF8String : "unknown error");
			return nil;
		}
		if (error)  /* compiled with warnings */
			HUSK_INFO("kernel compile log:\n%s", error.localizedDescription.UTF8String);
		return library;
		}
	}

	id<MTLLibrary> build_il(const void* bytes, size_t size)
	{
		dispatch_data_t data = dispatch_data_create(bytes, size,
			nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		NSError* error = nil;
		id<MTLLibrary> library = [m_device newLibraryWithData:data error:&error];
		if (!library) {
			HUSK_ERROR("metallib load failed: %s",
				error ? error.localizedDescription.UTF8String : "unknown error");
			return nil;
		}
		return library;
	}

	/* Load <name>.metal from the program directory: a self-contained
	   translation written by the build (tools/kernel_tool --text). */
	bool load_program_from_directory(const std::string& name)
	{
		if (m_program_dir.empty()) {
			HUSK_ERROR("program '%s' is not compiled and no program directory is set",
				name.c_str());
			return false;
		}
		const std::string src_path = m_program_dir + "/" + name + ".metal";
		const std::string source = read_file_string(src_path);
		if (source.empty()) {
			HUSK_ERROR("failed to read program source: %s", src_path.c_str());
			return false;
		}
		id<MTLLibrary> library = build_source(source);
		if (!library) return false;
		note_injected(name, source);
		m_programs[name] = library;
		HUSK_INFO("compiled program: %s", name.c_str());
		return true;
	}

	void install_program(const std::string& name, id<MTLLibrary> library)
	{
		m_programs[name] = library;
	}

	/* MSL injection happened at translation, so the source text decides */
	void note_injected(const std::string& name, const std::string& source)
	{
#ifdef HUSK_PROFILE
		if (source.find("__husk_prof") != std::string::npos)
			m_injected_programs.insert(name);
#else
		(void)name; (void)source;
#endif
	}

	bool ensure_program(const ProgramDesc& desc) override
	{
		if (!desc.name) {
			HUSK_ERROR("ensure_program: descriptor has no name");
			return false;
		}
		if (m_programs.find(desc.name) != m_programs.end())
			return true;
		if (!m_program_dir.empty() &&
		    std::filesystem::exists(m_program_dir + "/" + std::string(desc.name) + ".metal"))
			return true;

		id<MTLLibrary> library = nil;
		if (desc.il && desc.il_size) {
			library = build_il(desc.il, desc.il_size);
#ifdef HUSK_PROFILE
			/* metallibs come from the same profile build */
			if (library)
				m_injected_programs.insert(desc.name);
#endif
		}
		if (!library && desc.msl) {
			library = build_source(desc.msl);
			if (library)
				note_injected(desc.name, desc.msl);
		}
		if (!library) {
			HUSK_ERROR("ensure_program: no usable representation for '%s'", desc.name);
			return false;
		}
		install_program(desc.name, library);
		return true;
	}

	/* ---- Kernels ---- */

	Kernel get_kernel(const std::string& program_name, const std::string& kernel_name)
	{
		const std::string full_name = program_name + "::" + kernel_name;

		auto it = m_kernel_ids.find(full_name);
		if (it != m_kernel_ids.end())
			return { it->second };

		auto program_it = m_programs.find(program_name);
		if (program_it == m_programs.end()) {
			if (!load_program_from_directory(program_name))
				return {};
			program_it = m_programs.find(program_name);
		}

		@autoreleasepool {
		id<MTLFunction> function =
			[program_it->second newFunctionWithName:@(kernel_name.c_str())];
		if (!function) {
			HUSK_ERROR("kernel '%s' not found in program '%s'",
				kernel_name.c_str(), program_name.c_str());
			return {};
		}

		NSError* error = nil;
		id<MTLComputePipelineState> pipeline =
			[m_device newComputePipelineStateWithFunction:function error:&error];
		if (!pipeline) {
			HUSK_ERROR("pipeline creation failed for '%s': %s", full_name.c_str(),
				error ? error.localizedDescription.UTF8String : "unknown error");
			return {};
		}

		if (gpu_log_enabled()) {
			HUSK_INFO("%s: pipeline max threads %lu, execution width %lu",
				full_name.c_str(),
				(unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
				(unsigned long)pipeline.threadExecutionWidth);
		}

		const bool zone_counters =
			m_injected_programs.find(program_name) != m_injected_programs.end();
		m_kernels.push_back(KernelRecord{ pipeline, {}, full_name, zone_counters });
		m_kernel_names.push_back(full_name);
		const uint64_t id = (uint64_t)m_kernels.size();
		m_kernel_ids[full_name] = id;
		return { id };
		}
	}

	KernelRecord* resolve_kernel(Kernel handle, const char* operation)
	{
		if (handle.id == 0 || handle.id > m_kernels.size()) {
			HUSK_ERROR("%s: invalid kernel handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_kernels[handle.id - 1];
	}

	/* Kept ordered by index — dispatch packs by-value arguments in
	   argument order. */
	void stage_arg(KernelRecord& kernel, unsigned index,
	               id<MTLBuffer> buffer, const void* data, size_t size, size_t align)
	{
		auto it = kernel.args.begin();
		while (it != kernel.args.end() && it->index < index)
			++it;
		if (it == kernel.args.end() || it->index != index)
			it = kernel.args.insert(it, StagedArg{index, nil, {}});
		it->buffer = buffer;
		it->bytes.assign((const unsigned char*)data,
			(const unsigned char*)data + (data ? size : 0));
		it->align = align;
	}

	/* ---- Buffers ---- */

	Buffer store_mem(id<MTLBuffer> buffer, size_t size)
	{
		uint32_t slot;
		if (!m_free_mem_slots.empty()) {
			slot = m_free_mem_slots.back();
			m_free_mem_slots.pop_back();
			m_mems[slot].buffer = buffer;
			m_mems[slot].size = size;
		} else {
			m_mems.push_back(DeviceMemRecord{ buffer, size, 0 });
			slot = (uint32_t)m_mems.size() - 1;
		}
		m_total_allocated += size;
		return { ((uint64_t)m_mems[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	DeviceMemRecord* resolve_mem_record(Buffer handle, const char* operation)
	{
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_mems.size() ||
		    !m_mems[slot - 1].buffer || m_mems[slot - 1].generation != generation) {
			HUSK_ERROR("%s: invalid buffer handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_mems[slot - 1];
	}

	StreamState* resolve_stream(Stream handle, const char* operation)
	{
		if (handle.id == 0)
			return &m_default_stream;
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_streams.size() ||
		    !m_streams[slot - 1].alive || m_streams[slot - 1].generation != generation) {
			HUSK_ERROR("%s: invalid stream handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_streams[slot - 1];
	}

	EventRecord* resolve_event_record(Event handle, const char* operation)
	{
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_events.size() ||
		    !m_events[slot - 1].alive || m_events[slot - 1].generation != generation) {
			HUSK_ERROR("%s: invalid event handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_events[slot - 1];
	}

	/* Host writes go straight into shared memory, so any transfer still
	   in flight (a blit copy) must land first to preserve write order.
	   Bounded like wait_stream: a wedged queue never terminates its
	   buffers, and blits queue behind compute. */
	void sync_transfers()
	{
		if (!m_last_transfer)
			return;
		const auto wait_start = std::chrono::steady_clock::now();
		/* Fine-grained at first — transfers usually land in microseconds
		   and this sits on the tile-upload path — then coarse. */
		int waited_us = 0;
		for (; waited_us < HUSK_STREAM_WAIT_MS * 1000; ) {
			const MTLCommandBufferStatus status = m_last_transfer.status;
			if (status == MTLCommandBufferStatusCompleted ||
			    status == MTLCommandBufferStatusError)
				break;
			const int step = waited_us < 10000 ? 50 : 1000;
			usleep(step);
			waited_us += step;
		}
		if (waited_us >= HUSK_STREAM_WAIT_MS * 1000)
			HUSK_ERROR("sync_transfers: transfer did not complete within %d ms "
				"(faulted or wedged queue) — abandoning the wait",
				HUSK_STREAM_WAIT_MS);
		if (gpu_log_enabled()) {
			const double wait_ms = std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - wait_start).count();
			if (wait_ms > 1.0)
				HUSK_INFO("sync_transfers: waited %.1f ms", wait_ms);
		}
		m_last_transfer = nil;
	}

	/* ---- BackendDevice ---- */

	~MetalDevice() override
	{
		cleanup();
	}

	const DeviceInfo& info() const override
	{
		return device_info;
	}

	void set_program_directory(const char* path) override
	{
		std::string dir = path ? path : "";
		if (!dir.empty() && std::filesystem::path(dir).is_relative())
			dir = module_directory() + "/" + dir;
		m_program_dir = dir;
	}

	bool compile_program(const char* name, const char* source) override
	{
		id<MTLLibrary> library = build_source(source);
		if (!library) return false;
		note_injected(name, source);
		install_program(name, library);
		return true;
	}

	bool load_program_il(const char* name, const void* bytes, size_t size) override
	{
		id<MTLLibrary> library = build_il(bytes, size);
		if (!library) return false;
		install_program(name, library);
		return true;
	}

	bool has_program(const char* name) override
	{
		return m_programs.find(name) != m_programs.end();
	}

	bool load_program_from_directory(const char* name) override
	{
		return load_program_from_directory(std::string(name));
	}

	Kernel get_kernel(const char* program, const char* kernel) override
	{
		return get_kernel(std::string(program), std::string(kernel));
	}

	bool set_kernel_arg(Kernel kernel, unsigned arg_index, const void* data,
	                    size_t size, size_t align) override
	{
		KernelRecord* record = resolve_kernel(kernel, "set_kernel_arg");
		if (!record) return false;
		stage_arg(*record, arg_index, nil, data, size, align);
		return true;
	}

	bool set_mem_arg(Kernel kernel, unsigned& arg_index, Buffer mem) override
	{
		KernelRecord* record = resolve_kernel(kernel, "set_mem_arg");
		if (!record) return false;
		DeviceMemRecord* mem_record = resolve_mem_record(mem, "set_mem_arg");
		if (!mem_record) return false;
		stage_arg(*record, arg_index, mem_record->buffer, nullptr, 0, 0);
		arg_index++;
		return true;
	}

	/* The render thread has no autorelease pool of its own, so every
	   method that creates transient Metal objects drains one — leaked
	   command buffers otherwise accumulate per dispatch and keep their
	   referenced resources alive. */
	bool run_kernel(Kernel kernel, unsigned work_dim,
	                const size_t* global_work_size,
	                const size_t* local_work_size,
	                const size_t* global_work_offset,
	                Stream stream) override
	{
		KernelRecord* record = resolve_kernel(kernel, "run_kernel");
		if (!record) return false;
		StreamState* s = resolve_stream(stream, "run_kernel");
		if (!s) return false;
		if (!s->event)
			s->event = [m_device newSharedEvent];
		@autoreleasepool {

		id<MTLCommandBuffer> command_buffer = [m_queue commandBuffer];
		for (const auto& wait : s->pending_waits)
			[command_buffer encodeWaitForEvent:wait.first value:wait.second];
		s->pending_waits.clear();
		id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
		[encoder setComputePipelineState:record->pipeline];

		/* Buffer arguments take consecutive bindings in argument order.
		   By-value arguments pack into one struct bound after them,
		   mirroring the entry rewrite in the shared dialect (see
		   kernel_dialect.h): members in argument order, each at its
		   staged host alignment, matching MSL struct layout as long as
		   the host type mirrors the device type. The global work offset
		   trails as a uint3. */
		unsigned slot = 0;
		std::vector<unsigned char> value_args;
		for (const StagedArg& arg : record->args) {
			if (arg.buffer) {
				[encoder setBuffer:arg.buffer offset:0 atIndex:slot++];
				continue;
			}
			const size_t align = arg.align ? arg.align
				: arg.bytes.empty() ? 1
				: arg.bytes.size() < 16 ? arg.bytes.size() : 16;
			value_args.resize((value_args.size() + align - 1) / align * align, 0);
			value_args.insert(value_args.end(), arg.bytes.begin(), arg.bytes.end());
		}
		if (record->zone_counters)
			[encoder setBuffer:m_zone_counters offset:0 atIndex:slot++];
		uint32_t offset[4] = {};
		for (unsigned d = 0; global_work_offset && d < work_dim; ++d)
			offset[d] = (uint32_t)global_work_offset[d];
		value_args.resize((value_args.size() + 15) / 16 * 16, 0);
		value_args.insert(value_args.end(),
			(const unsigned char*)offset, (const unsigned char*)offset + sizeof(offset));
		[encoder setBytes:value_args.data() length:value_args.size() atIndex:slot];

		MTLSize grid = MTLSizeMake(
			global_work_size[0],
			work_dim > 1 ? global_work_size[1] : 1,
			work_dim > 2 ? global_work_size[2] : 1);

		MTLSize threadgroup;
		if (local_work_size) {
			threadgroup = MTLSizeMake(
				local_work_size[0],
				work_dim > 1 ? local_work_size[1] : 1,
				work_dim > 2 ? local_work_size[2] : 1);
		} else if (work_dim == 1) {
			const NSUInteger max_threads = record->pipeline.maxTotalThreadsPerThreadgroup;
			threadgroup = MTLSizeMake(max_threads < 256 ? max_threads : 256, 1, 1);
		} else {
			threadgroup = MTLSizeMake(16, 16, 1);
		}

		[encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
		[encoder endEncoding];
		{
			const std::string name = record->name;
			const bool log = gpu_log_enabled();
			[command_buffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
				if (cb.error)
					HUSK_ERROR("%s: command buffer failed: %s", name.c_str(),
						cb.error.localizedDescription.UTF8String);
				if (log)
					HUSK_INFO("%s: %.1f ms gpu, %.1f ms queued",
						name.c_str(),
						(cb.GPUEndTime - cb.GPUStartTime) * 1000.0,
						(cb.GPUStartTime - cb.kernelEndTime) * 1000.0);
			}];
		}
		if (m_profiling)
			note_dispatch(command_buffer, kernel, stream,
				work_dim, global_work_size, global_work_offset);
		[command_buffer encodeSignalEvent:s->event value:++s->counter];
		[command_buffer commit];
		}
		return true;
	}

	void note_dispatch(id<MTLCommandBuffer> cb, Kernel kernel, Stream stream,
	                   unsigned work_dim,
	                   const size_t* global_work_size,
	                   const size_t* global_work_offset)
	{
		if (m_pending.size() >= PROF_PENDING_CAP) {
			if (!m_prof_drop_logged) {
				HUSK_ERROR("dispatch profiling: pending cap reached, "
					"dropping oldest records (drain more often)");
				m_prof_drop_logged = true;
			}
			m_pending.pop_front();
		}
		size_t work_size = 1;
		for (unsigned d = 0; d < work_dim; ++d)
			work_size *= global_work_size[d];
		m_pending.push_back(PendingDispatch{
			cb, m_kernel_names[kernel.id - 1].c_str(), stream.id,
			m_prof_sequence++,
			global_work_offset ? global_work_offset[0] : 0, work_size });
	}

	bool set_dispatch_profiling(bool enabled) override
	{
		m_profiling = enabled;
		return true;
	}

	bool drain_profile_counters(unsigned* out, int count) override
	{
		if (!m_zone_counters || count <= 0) return false;
		const int n = count < PROF_ZONE_COUNT ? count : PROF_ZONE_COUNT;
		memcpy(out, m_zone_counters.contents, (size_t)n * sizeof(unsigned));
		memset(m_zone_counters.contents, 0, PROF_ZONE_COUNT * sizeof(unsigned));
		return true;
	}

	int drain_dispatch_records(DispatchRecord* out, int capacity) override
	{
		int count = 0;
		for (size_t i = 0; i < m_pending.size() && count < capacity; ) {
			PendingDispatch& pending = m_pending[i];
			const MTLCommandBufferStatus status = pending.cb.status;
			if (status != MTLCommandBufferStatusCompleted &&
			    status != MTLCommandBufferStatusError) {
				++i;
				continue;
			}
			if (status == MTLCommandBufferStatusCompleted) {
				const double queued = pending.cb.kernelEndTime;
				const double start = pending.cb.GPUStartTime;
				const double end = pending.cb.GPUEndTime;
				if (m_prof_base == 0.0)
					m_prof_base = queued < start ? queued : start;
				DispatchRecord& record = out[count++];
				record.kernel = pending.kernel;
				record.stream = pending.stream;
				record.sequence = pending.sequence;
				record.work_offset = pending.work_offset;
				record.work_size = pending.work_size;
				record.queue_ns = start > queued ? (uint64_t)((start - queued) * 1e9) : 0;
				record.start_ns = (uint64_t)((start - m_prof_base) * 1e9);
				record.end_ns = (uint64_t)((end - m_prof_base) * 1e9);
			}
			m_pending.erase(m_pending.begin() + (long)i);
		}
		return count;
	}

	Stream create_stream() override
	{
		uint32_t slot;
		if (!m_free_stream_slots.empty()) {
			slot = m_free_stream_slots.back();
			m_free_stream_slots.pop_back();
		} else {
			m_streams.push_back(StreamState{});
			slot = (uint32_t)m_streams.size() - 1;
		}
		m_streams[slot].alive = true;
		m_streams[slot].counter = 0;
		m_streams[slot].event = nil;
		m_streams[slot].pending_waits.clear();
		return { ((uint64_t)m_streams[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	void release_stream(Stream stream) override
	{
		if (!stream) return;
		StreamState* s = resolve_stream(stream, "release_stream");
		if (!s) return;
		wait_stream(*s);
		s->alive = false;
		s->event = nil;
		s->pending_waits.clear();
		s->generation++;
		m_free_stream_slots.push_back((uint32_t)(stream.id & 0xffffffffu) - 1);
	}

	Event record_event(Stream stream) override
	{
		StreamState* s = resolve_stream(stream, "record_event");
		if (!s) return {};
		uint32_t slot;
		if (!m_free_event_slots.empty()) {
			slot = m_free_event_slots.back();
			m_free_event_slots.pop_back();
		} else {
			m_events.push_back(EventRecord{});
			slot = (uint32_t)m_events.size() - 1;
		}
		m_events[slot].alive = true;
		m_events[slot].event = s->event;
		m_events[slot].value = s->counter;
		return { ((uint64_t)m_events[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	bool wait_event(Stream stream, Event event) override
	{
		StreamState* s = resolve_stream(stream, "wait_event");
		if (!s) return false;
		EventRecord* record = resolve_event_record(event, "wait_event");
		if (!record) return false;
		if (record->event && record->event.signaledValue < record->value)
			s->pending_waits.emplace_back(record->event, record->value);
		return true;
	}

	bool event_complete(Event event) override
	{
		EventRecord* record = resolve_event_record(event, "event_complete");
		if (!record) return true;
		return !record->event || record->event.signaledValue >= record->value;
	}

	void release_event(Event event) override
	{
		if (!event) return;
		EventRecord* record = resolve_event_record(event, "release_event");
		if (!record) return;
		record->alive = false;
		record->event = nil;
		record->generation++;
		m_free_event_slots.push_back((uint32_t)(event.id & 0xffffffffu) - 1);
	}

	void finish_stream(Stream stream) override
	{
		StreamState* s = resolve_stream(stream, "finish_stream");
		if (!s) return;
		wait_stream(*s);
	}

	Buffer create_buffer(size_t size, MemFlag flags) override
	{
		(void)flags;  /* shared storage serves every access pattern */
		id<MTLBuffer> buffer = [m_device
			newBufferWithLength:size options:MTLResourceStorageModeShared];
		if (!buffer) {
			HUSK_ERROR("create_buffer: allocation of %llu bytes failed",
				(unsigned long long)size);
			return {};
		}
		/* Shared buffers allocate their pages lazily, and taking the
		   faults from the GPU runs orders of magnitude below memory
		   bandwidth — first use of a large fresh buffer can stall the
		   queue for seconds. Touch the pages from the CPU instead. */
		const auto touch_start = std::chrono::steady_clock::now();
		memset(buffer.contents, 0, size);
		if (gpu_log_enabled() && size >= (16 << 20)) {
			const double touch_ms = std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - touch_start).count();
			HUSK_INFO("create_buffer %zu MB: touched in %.1f ms", size >> 20, touch_ms);
		}
		return store_mem(buffer, size);
	}

	Buffer write_buffer(const void* data, size_t size, MemFlag flags) override
	{
		const Buffer handle = create_buffer(size, flags);
		if (!handle) return {};
		memcpy(resolve_mem_record(handle, "write_buffer")->buffer.contents, data, size);
		return handle;
	}

	/* Blocking reads order against the null stream only, matching the
	   header contract; other streams need an event or finish first. */
	void read_buffer(Buffer mem, void* data, size_t size) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "read_buffer");
		if (!record) return;
		const auto wait_start = std::chrono::steady_clock::now();
		wait_stream(m_default_stream);
		if (gpu_log_enabled()) {
			const double wait_ms = std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - wait_start).count();
			HUSK_INFO("read_buffer: waited %.1f ms, copied %zu bytes", wait_ms, size);
		}
		memcpy(data, record->buffer.contents, size);
	}

	bool update_buffer(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "update_buffer");
		if (!record) return false;
		sync_transfers();
		memcpy((unsigned char*)record->buffer.contents + offset, data, size);
		return true;
	}

	bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		return update_buffer(mem, data, size, offset);
	}

	bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                 size_t src_offset, size_t dst_offset) override
	{
		DeviceMemRecord* src_record = resolve_mem_record(src, "copy_buffer");
		DeviceMemRecord* dst_record = resolve_mem_record(dst, "copy_buffer");
		if (!src_record || !dst_record) return false;

		@autoreleasepool {
		id<MTLCommandBuffer> command_buffer = [m_queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
		[blit copyFromBuffer:src_record->buffer sourceOffset:src_offset
		        toBuffer:dst_record->buffer destinationOffset:dst_offset size:size];
		[blit endEncoding];
		if (gpu_log_enabled()) {
			const size_t logged_size = size;
			[command_buffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
				HUSK_INFO("copy_buffer %zu MB: %.1f ms gpu, %.1f ms queued",
					logged_size >> 20,
					(cb.GPUEndTime - cb.GPUStartTime) * 1000.0,
					(cb.GPUStartTime - cb.kernelEndTime) * 1000.0);
			}];
		}
		[command_buffer commit];
		m_last_transfer = command_buffer;
		}
		return true;
	}

	bool zero_buffer(Buffer mem, size_t size, size_t offset) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "zero_buffer");
		if (!record) return false;

		@autoreleasepool {
		id<MTLCommandBuffer> command_buffer = [m_queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
		[blit fillBuffer:record->buffer range:NSMakeRange(offset, size) value:0];
		[blit endEncoding];
		[command_buffer commit];
		m_last_transfer = command_buffer;
		}
		return true;
	}

	void release_buffer(Buffer mem) override
	{
		if (!mem) return;
		DeviceMemRecord* record = resolve_mem_record(mem, "release_buffer");
		if (!record) return;
		m_total_allocated -= record->size;
		record->buffer = nil;
		record->size = 0;
		record->generation++;
		m_free_mem_slots.push_back((uint32_t)(mem.id & 0xffffffffu) - 1);
	}

	size_t total_allocated() const override
	{
		return m_total_allocated;
	}

	void flush() override
	{
		/* dispatch and copies commit immediately; nothing is held back */
	}

	void finish() override
	{
		sync_transfers();
		wait_stream(m_default_stream);
		for (StreamState& s : m_streams)
			if (s.alive)
				wait_stream(s);
	}

	void finish_transfers() override
	{
		sync_transfers();
	}
};

} /* anonymous namespace */

/* ---- Factory ---- */

BackendDevice* metal_create_device(int index)
{
	EnumeratedDevices& found = enumerated();
	if (index < 0 || index >= (int)found.devices.size()) {
		HUSK_ERROR("metal_create_device: invalid index %d", index);
		return nullptr;
	}
	MetalDevice* device = new MetalDevice();
	device->device_info = found.infos[(size_t)index];
	if (!device->initialize(found.devices[(size_t)index])) {
		delete device;
		return nullptr;
	}
	return device;
}

} /* namespace husk */
