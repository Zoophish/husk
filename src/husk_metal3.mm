/* Metal 3 backend, for systems before macOS 26. husk_metal4.mm is the
   backend for later ones. Compiled as Objective-C++ with ARC. */

#include "backend.h"
#include "platform.h"

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace husk {

#define HUSK_INFO(...)  log_info(__VA_ARGS__)
#define HUSK_ERROR(...) log_error(__VA_ARGS__)

/* Sparse buffers are Metal 4 placement sparse buffers, mapped onto
   placement heaps of fixed slab size that are released when empty. */
static constexpr MTLSparsePageSize SPARSE_PAGE = MTLSparsePageSize256;
static constexpr size_t SPARSE_CHUNK_BYTES = 2u << 20;
static constexpr size_t SPARSE_SLAB_BYTES = 64u << 20;

static bool placement_sparse_available()
{
	if (@available(macOS 26.0, *))
		return true;
	return false;
}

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
		if (validating()) {
			/* Metal reads these variables when the process first uses it. */
			setenv("MTL_DEBUG_LAYER", "1", 0);
			setenv("MTL_SHADER_VALIDATION", "1", 0);
			setenv("MTL_SHADER_VALIDATION_REPORT_TO_STDERR", "1", 0);
		}
		@autoreleasepool {
		NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
		for (id<MTLDevice> device in all) {
			DeviceInfo info;
			info.api = Api::METAL;
			info.enum_index = (int)found.devices.size();
			snprintf(info.name, sizeof(info.name), "%s", device.name.UTF8String);
			snprintf(info.vendor, sizeof(info.vendor), "Apple");
			snprintf(info.version, sizeof(info.version), "Metal 3");
			info.type = DeviceType::GPU;
			info.global_mem_bytes = (size_t)device.recommendedMaxWorkingSetSize;
			info.max_alloc_bytes = (size_t)device.maxBufferLength;
			info.max_work_group_size = (size_t)device.maxThreadsPerThreadgroup.width;
			info.compute_units = 0;  /* not exposed by Metal */
			info.can_compile_source = true;
			info.supports_il = true;  /* metallib via load_program_il */
			info.unified_memory = device.hasUnifiedMemory;
			info.share_alignment = info.unified_memory ? (size_t)getpagesize() : 0;
			info.sparse_chunk_bytes = placement_sparse_available() ? SPARSE_CHUNK_BYTES : 0;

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

/* A placement heap carved into chunk-sized slots. */
struct SparseSlab {
	id<MTLHeap> heap = nil;
	std::vector<uint8_t> used;
	size_t used_count = 0;
};

/* Commit state of a sparse buffer and, per chunk, the slab slot mapped
   behind it. */
struct SparseMapping {
	size_t reserved;
	std::vector<uint8_t> committed;
	std::vector<uint32_t> slab;
	std::vector<uint32_t> slot;

	explicit SparseMapping(size_t reserved_bytes)
		: reserved(reserved_bytes),
		  committed((reserved_bytes + SPARSE_CHUNK_BYTES - 1) / SPARSE_CHUNK_BYTES, 0),
		  slab(committed.size(), 0), slot(committed.size(), 0) {}

	size_t bytes(size_t i) const
	{
		const size_t start = i * SPARSE_CHUNK_BYTES;
		return reserved - start < SPARSE_CHUNK_BYTES ? reserved - start : SPARSE_CHUNK_BYTES;
	}

	size_t committed_bytes() const
	{
		size_t total = 0;
		for (size_t i = 0; i < committed.size(); ++i)
			if (committed[i]) total += bytes(i);
		return total;
	}

	/* Chunk indices covering [offset, offset + size); false outside the reservation. */
	bool range(size_t offset, size_t size, size_t* first, size_t* end) const
	{
		if (size == 0 || offset > reserved || size > reserved - offset)
			return false;
		*first = offset / SPARSE_CHUNK_BYTES;
		*end = (offset + size + SPARSE_CHUNK_BYTES - 1) / SPARSE_CHUNK_BYTES;
		return true;
	}
};

/* Sparse buffers use private storage: host access blits through
   staging, and their memory is counted per slab. */
struct DeviceMemRecord {
	id<MTLBuffer> buffer;
	size_t size;
	uint32_t generation;
	std::unique_ptr<SparseMapping> sparse;  /* null for ordinary buffers */

	/* Bytes counted in total_allocated. */
	size_t held() const { return sparse || shared ? 0 : size; }
	bool shared = false;    /* memory of the caller's */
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

	/* Mapping updates run on the Metal 4 queue and are undefined while
	   any command touching the buffer runs on the classic queue; the two
	   queues order against each other only through shared events. Each
	   classic command buffer waits for every mapping enqueued so far
	   (m_map_event) and signals its own completion (m_submit_event);
	   each mapping batch waits for every classic buffer committed so far
	   (m_submit_event) and signals the mapping (m_map_event). Counters
	   captured under m_order_mutex give each side a barrier against only
	   the work enqueued before it — no cycle. The critical section is
	   host-side enqueue only; the blocking wait for a mapping to land
	   runs outside the lock, so a commit from any thread never stalls a
	   dispatch that holds no lock. */
	std::mutex m_order_mutex;
	/* only used where the system has them, see @available below */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
	id<MTL4CommandQueue> m_map_queue = nil;
	id<MTLSharedEvent> m_map_event = nil;
	id<MTLSharedEvent> m_submit_event = nil;
	uint64_t m_map_counter = 0;
	uint64_t m_submit_counter = 0;
	size_t m_tile_bytes = 0;
	std::vector<SparseSlab> m_slabs;
	/* Binding a sparse buffer makes the buffer resident but not the
	   placement heaps backing its pages; those must be in a residency
	   set attached to the queue or reads return zero. */
	id<MTLResidencySet> m_slab_residency = nil;
#pragma clang diagnostic pop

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
		if (@available(macOS 26.0, *)) {
			m_map_queue = [device newMTL4CommandQueue];
			m_map_event = [device newSharedEvent];
			m_submit_event = [device newSharedEvent];
			m_tile_bytes = [device sparseTileSizeInBytesForSparsePageSize:SPARSE_PAGE];
			MTLResidencySetDescriptor* residency_desc = [MTLResidencySetDescriptor new];
			NSError* residency_error = nil;
			m_slab_residency = [device newResidencySetWithDescriptor:residency_desc
				error:&residency_error];
			if (m_slab_residency)
				[m_queue addResidencySet:m_slab_residency];
		}
		if (!m_map_queue || !m_map_event || !m_submit_event || !m_slab_residency ||
		    m_tile_bytes == 0 || SPARSE_CHUNK_BYTES % m_tile_bytes != 0)
			device_info.sparse_chunk_bytes = 0;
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
		m_slabs.clear();
		m_map_queue = nil;
		m_map_event = nil;
		m_submit_event = nil;
		m_slab_residency = nil;
		m_map_counter = 0;
		m_submit_counter = 0;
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

	/* Load <name> from the program directory: the precompiled library
	   if current, else the source translation. */
	bool load_program_from_directory(const std::string& name)
	{
		if (m_program_dir.empty()) {
			HUSK_ERROR("program '%s' is not compiled and no program directory is set",
				name.c_str());
			return false;
		}
		const std::string stem = m_program_dir + "/" + name;

		if (file_is_current(stem + ".metallib", stem + ".metal")) {
			const std::string image = read_file_string(stem + ".metallib");
			id<MTLLibrary> library =
				image.empty() ? nil : build_il(image.data(), image.size());
			if (library) {
				note_injected(name, read_file_string(stem + ".metal"));
				m_programs[name] = library;
				HUSK_INFO("loaded program: %s", name.c_str());
				return true;
			}
		}

		const std::string source = read_file_string(stem + ".metal");
		if (source.empty()) {
			HUSK_ERROR("failed to read program source: %s.metal", stem.c_str());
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
		note_translation(name, source);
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
		    (std::filesystem::exists(m_program_dir + "/" + std::string(desc.name) + ".metal") ||
		     std::filesystem::exists(m_program_dir + "/" + std::string(desc.name) + ".metallib")))
			return true;

		id<MTLLibrary> library = nil;
		if (desc.il && desc.il_size) {
			library = build_il(desc.il, desc.il_size);
			if (library && desc.msl)
				note_injected(desc.name, desc.msl);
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

	Buffer store_mem(id<MTLBuffer> buffer, size_t size, SparseMapping* sparse = nullptr)
	{
		uint32_t slot;
		if (!m_free_mem_slots.empty()) {
			slot = m_free_mem_slots.back();
			m_free_mem_slots.pop_back();
			m_mems[slot].buffer = buffer;
			m_mems[slot].size = size;
		} else {
			m_mems.push_back(DeviceMemRecord{ buffer, size, 0, nullptr, false });
			slot = (uint32_t)m_mems.size() - 1;
		}
		m_mems[slot].sparse.reset(sparse);
		m_total_allocated += m_mems[slot].held();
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
		id<MTLCommandBuffer> last;
		{
			/* Snapshot under the lock: workers reassign m_last_transfer
			   from their own blits. The queue is FIFO, so the snapshot
			   covers every transfer committed before it. Left in place —
			   clearing it would let one thread's wait skip another's
			   in-flight transfer; a completed snapshot waits for free. */
			std::lock_guard<std::mutex> order(m_order_mutex);
			last = m_last_transfer;
		}
		if (!last)
			return;
		const auto wait_start = std::chrono::steady_clock::now();
		/* Fine-grained at first — transfers usually land in microseconds
		   and this sits on the tile-upload path — then coarse. */
		int waited_us = 0;
		for (; waited_us < HUSK_STREAM_WAIT_MS * 1000; ) {
			const MTLCommandBufferStatus status = last.status;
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
			dir = platform::module_directory() + "/" + dir;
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
	size_t kernel_max_local_size(Kernel kernel) override
	{
		KernelRecord* record = resolve_kernel(kernel, "kernel_max_local_size");
		if (!record) return 0;
		return (size_t)record->pipeline.maxTotalThreadsPerThreadgroup;
	}

	bool run_kernel(Kernel kernel, unsigned work_dim,
	                const size_t* global_work_size,
	                const size_t* local_work_size,
	                const size_t* global_work_offset,
	                Stream stream) override
	{
		return dispatch(kernel, work_dim, global_work_size, local_work_size, global_work_offset, stream, nil, 0);
	}

	bool run_kernel_indirect(Kernel kernel, unsigned work_dim, Buffer args, size_t offset,
	                         const size_t* max_global_work_size, const size_t* local_work_size,
	                         Stream stream) override
	{
		DeviceMemRecord* counts = resolve_mem_record(args, "run_kernel_indirect");
		return counts && dispatch(kernel, work_dim, max_global_work_size, local_work_size, nullptr, stream, counts->buffer, offset);
	}

	bool dispatch(Kernel kernel, unsigned work_dim, const size_t* global_work_size, const size_t* local_work_size,
	              const size_t* global_work_offset, Stream stream, id<MTLBuffer> counts, size_t counts_offset)
	{
		KernelRecord* record = resolve_kernel(kernel, "run_kernel");
		if (!record) return false;
		StreamState* s = resolve_stream(stream, "run_kernel");
		if (!s) return false;
		if (!s->event)
			s->event = [m_device newSharedEvent];
		@autoreleasepool {

		std::lock_guard<std::mutex> order(m_order_mutex);
		id<MTLCommandBuffer> command_buffer = ordered_commands();
		for (const auto& wait : s->pending_waits)
			[command_buffer encodeWaitForEvent:wait.first value:wait.second];
		s->pending_waits.clear();
		id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
		[encoder setComputePipelineState:record->pipeline];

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

		if (counts)
			[encoder dispatchThreadgroupsWithIndirectBuffer:counts indirectBufferOffset:counts_offset threadsPerThreadgroup:threadgroup];
		else
			[encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
		[encoder endEncoding];
		{
			const std::string name = record->name;
			const bool log = gpu_log_enabled();
			const std::shared_ptr<Fault> fault = this->fault();
			[command_buffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
				if (cb.error)
					fault->raise(name + ": " + cb.error.localizedDescription.UTF8String);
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
		commit_ordered(command_buffer);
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

	Buffer share_buffer(void* data, size_t size, MemFlag flags) override
	{
		(void)flags;
		id<MTLBuffer> buffer = [m_device newBufferWithBytesNoCopy:data length:size
			options:MTLResourceStorageModeShared deallocator:nil];
		if (!buffer) {
			HUSK_ERROR("share_buffer: Metal refused %zu bytes at %p", size, data);
			return {};
		}
		const Buffer mem = store_mem(buffer, size);
		m_total_allocated -= size;
		m_mems[(uint32_t)(mem.id & 0xffffffffu) - 1].shared = true;
		return mem;
	}

	void* host_pointer(Buffer mem) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "host_pointer");
		return record && !record->sparse ? record->buffer.contents : nullptr;
	}

	size_t buffer_size(Buffer mem) override
	{
		const uint32_t slot = (uint32_t)(mem.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(mem.id >> 32);
		return slot && slot <= m_mems.size() && m_mems[slot - 1].buffer && m_mems[slot - 1].generation == generation
			? m_mems[slot - 1].size : 0;
	}

	/* ---- Sparse buffers ---- */

	Buffer reserve_buffer(size_t size, MemFlag flags) override
	{
		(void)flags;
		if (device_info.sparse_chunk_bytes == 0) {
			HUSK_ERROR("reserve_buffer: placement sparse buffers need Metal 4");
			return {};
		}
		id<MTLBuffer> buffer = nil;
		if (@available(macOS 26.0, *))
			buffer = [m_device newBufferWithLength:size
			                               options:MTLResourceStorageModePrivate
			               placementSparsePageSize:SPARSE_PAGE];
		if (!buffer) {
			HUSK_ERROR("reserve_buffer: reservation of %llu bytes failed",
				(unsigned long long)size);
			return {};
		}
		return store_mem(buffer, size, new SparseMapping(size));
	}

	/* Sparse record and the chunk range of [offset, offset + size). */
	DeviceMemRecord* resolve_sparse(Buffer mem, size_t offset, size_t size,
	                                size_t* first, size_t* end, const char* operation)
	{
		DeviceMemRecord* record = resolve_mem_record(mem, operation);
		if (!record) return nullptr;
		if (!record->sparse) {
			HUSK_ERROR("%s: buffer is not sparse", operation);
			return nullptr;
		}
		if (!record->sparse->range(offset, size, first, end)) {
			HUSK_ERROR("%s: range [%zu, +%zu) outside the reservation", operation, offset, size);
			return nullptr;
		}
		return record;
	}

	/* A free slot, allocating a new slab when every slab is full. */
	bool acquire_slot(uint32_t* slab_index, uint32_t* slot)
	{
		const size_t slots = SPARSE_SLAB_BYTES / SPARSE_CHUNK_BYTES;
		for (size_t s = 0; s < m_slabs.size(); ++s) {
			SparseSlab& slab = m_slabs[s];
			if (!slab.heap || slab.used_count == slots)
				continue;
			for (size_t i = 0; i < slots; ++i) {
				if (slab.used[i]) continue;
				*slab_index = (uint32_t)s;
				*slot = (uint32_t)i;
				return true;
			}
		}
		id<MTLHeap> heap = nil;
		if (@available(macOS 26.0, *)) {
			MTLHeapDescriptor* desc = [MTLHeapDescriptor new];
			desc.type = MTLHeapTypePlacement;
			desc.size = SPARSE_SLAB_BYTES;
			desc.storageMode = MTLStorageModePrivate;
			desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
			desc.sparsePageSize = SPARSE_PAGE;
			desc.maxCompatiblePlacementSparsePageSize = SPARSE_PAGE;
			heap = [m_device newHeapWithDescriptor:desc];
		}
		if (!heap) {
			HUSK_ERROR("commit_buffer: slab allocation of %zu MB failed", SPARSE_SLAB_BYTES >> 20);
			return false;
		}
		if (@available(macOS 26.0, *)) {
			[m_slab_residency addAllocation:heap];
			[m_slab_residency commit];
		}
		size_t s = 0;
		while (s < m_slabs.size() && m_slabs[s].heap) s++;
		if (s == m_slabs.size())
			m_slabs.push_back(SparseSlab{});
		m_slabs[s].heap = heap;
		m_slabs[s].used.assign(slots, 0);
		m_slabs[s].used_count = 0;
		m_total_allocated += SPARSE_SLAB_BYTES;
		*slab_index = (uint32_t)s;
		*slot = 0;
		return true;
	}

	/* m_order_mutex held. The mapping queue must not run this batch
	   until every classic buffer committed so far has completed. */
	void map_batch_begin()
	{
		if (@available(macOS 26.0, *))
			[m_map_queue waitForEvent:m_submit_event value:m_submit_counter];
	}

	/* m_order_mutex held. Signal the mapping and return its counter; the
	   caller waits for it outside the lock. */
	uint64_t map_batch_end()
	{
		if (@available(macOS 26.0, *))
			[m_map_queue signalEvent:m_map_event value:++m_map_counter];
		return m_map_counter;
	}

	/* m_order_mutex held. Order the buffer after every mapping enqueued
	   so far and report its completion so later mappings wait for it. */
	id<MTLCommandBuffer> ordered_commands()
	{
		id<MTLCommandBuffer> command_buffer = [m_queue commandBuffer];
		if (m_submit_event)
			[command_buffer encodeWaitForEvent:m_map_event value:m_map_counter];
		return command_buffer;
	}

	void commit_ordered(id<MTLCommandBuffer> command_buffer)
	{
		if (m_submit_event)
			[command_buffer encodeSignalEvent:m_submit_event value:++m_submit_counter];
		[command_buffer commit];
	}

	/* Block until a mapping batch has landed. Never call under
	   m_order_mutex: the wait can trail in-flight classic work. */
	void wait_mapping(uint64_t target)
	{
		if (@available(macOS 12.0, *)) {
			if (![m_map_event waitUntilSignaledValue:target timeoutMS:HUSK_STREAM_WAIT_MS])
				HUSK_ERROR("sparse mapping did not complete within %d ms", HUSK_STREAM_WAIT_MS);
		}
	}

	void map_chunk(DeviceMemRecord& record, size_t i, uint32_t slab_index, uint32_t slot)
	{
		SparseSlab& slab = m_slabs[slab_index];
		const size_t tiles = SPARSE_CHUNK_BYTES / m_tile_bytes;
		if (@available(macOS 26.0, *)) {
			MTL4UpdateSparseBufferMappingOperation op;
			op.mode = MTLSparseTextureMappingModeMap;
			op.bufferRange = NSMakeRange(i * tiles, tiles);
			op.heapOffset = (size_t)slot * tiles;
			[m_map_queue updateBufferMappings:record.buffer heap:slab.heap operations:&op count:1];
		}
		slab.used[slot] = 1;
		slab.used_count++;
		record.sparse->committed[i] = 1;
		record.sparse->slab[i] = slab_index;
		record.sparse->slot[i] = slot;
	}

	void unmap_chunk(DeviceMemRecord& record, size_t i)
	{
		SparseSlab& slab = m_slabs[record.sparse->slab[i]];
		const size_t tiles = SPARSE_CHUNK_BYTES / m_tile_bytes;
		if (@available(macOS 26.0, *)) {
			MTL4UpdateSparseBufferMappingOperation op;
			op.mode = MTLSparseTextureMappingModeUnmap;
			op.bufferRange = NSMakeRange(i * tiles, tiles);
			op.heapOffset = 0;
			[m_map_queue updateBufferMappings:record.buffer heap:nil operations:&op count:1];
		}
		slab.used[record.sparse->slot[i]] = 0;
		slab.used_count--;
		record.sparse->committed[i] = 0;
	}

	/* Take the mutex, free slabs whose chunks are all unmapped. Call
	   after the unmap batch has landed (wait_mapping). */
	void release_empty_slabs()
	{
		std::lock_guard<std::mutex> order(m_order_mutex);
		bool removed = false;
		for (SparseSlab& slab : m_slabs) {
			if (!slab.heap || slab.used_count > 0)
				continue;
			if (@available(macOS 26.0, *))
				[m_slab_residency removeAllocation:slab.heap];
			removed = true;
			slab.heap = nil;
			m_total_allocated -= SPARSE_SLAB_BYTES;
		}
		if (removed) {
			if (@available(macOS 26.0, *))
				[m_slab_residency commit];
		}
	}

	bool commit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		DeviceMemRecord* record = resolve_sparse(mem, offset, size, &first, &end, "commit_buffer");
		if (!record) return false;
		@autoreleasepool {
		bool ok = true;
		uint64_t target = 0;
		{
			std::lock_guard<std::mutex> order(m_order_mutex);
			bool touched = false;
			for (size_t i = first; ok && i < end; ++i) {
				if (record->sparse->committed[i])
					continue;
				if (!touched) {
					map_batch_begin();
					touched = true;
				}
				uint32_t slab_index, slot;
				ok = acquire_slot(&slab_index, &slot);
				if (ok)
					map_chunk(*record, i, slab_index, slot);
			}
			if (touched)
				target = map_batch_end();
		}
		if (target)
			wait_mapping(target);
		return ok;
		}
	}

	bool decommit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		DeviceMemRecord* record = resolve_sparse(mem, offset, size, &first, &end, "decommit_buffer");
		if (!record) return false;
		@autoreleasepool {
		uint64_t target = 0;
		{
			std::lock_guard<std::mutex> order(m_order_mutex);
			bool touched = false;
			for (size_t i = first; i < end; ++i) {
				if (!record->sparse->committed[i])
					continue;
				if (!touched) {
					map_batch_begin();
					touched = true;
				}
				unmap_chunk(*record, i);
			}
			if (touched)
				target = map_batch_end();
		}
		if (target) {
			wait_mapping(target);
			release_empty_slabs();
		}
		}
		return true;
	}

	/* The command buffer retains the staging buffer until the copy completes. */
	void blit_to_private(id<MTLBuffer> dst, size_t offset, const void* data, size_t size)
	{
		@autoreleasepool {
		id<MTLBuffer> staging = [m_device newBufferWithBytes:data length:size
			options:MTLResourceStorageModeShared];
		std::lock_guard<std::mutex> order(m_order_mutex);
		id<MTLCommandBuffer> command_buffer = ordered_commands();
		id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
		[blit copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:offset size:size];
		[blit endEncoding];
		commit_ordered(command_buffer);
		m_last_transfer = command_buffer;
		}
	}

	size_t committed_bytes(Buffer mem) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "committed_bytes");
		if (!record || !record->sparse)
			return 0;
		std::lock_guard<std::mutex> order(m_order_mutex);
		return record->sparse->committed_bytes();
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
		if (record->sparse) {
			@autoreleasepool {
			id<MTLBuffer> staging = [m_device newBufferWithLength:size
				options:MTLResourceStorageModeShared];
			id<MTLCommandBuffer> command_buffer;
			{
				std::lock_guard<std::mutex> order(m_order_mutex);
				command_buffer = ordered_commands();
				id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
				[blit copyFromBuffer:record->buffer sourceOffset:0 toBuffer:staging
				        destinationOffset:0 size:size];
				[blit endEncoding];
				commit_ordered(command_buffer);
			}
			[command_buffer waitUntilCompleted];
			memcpy(data, staging.contents, size);
			}
			return;
		}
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
		if (record->sparse) {
			blit_to_private(record->buffer, offset, data, size);
			sync_transfers();
			return true;
		}
		sync_transfers();
		memcpy((unsigned char*)record->buffer.contents + offset, data, size);
		return true;
	}

	bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "update_buffer_async");
		if (!record) return false;
		if (record->sparse) {
			blit_to_private(record->buffer, offset, data, size);
			return true;
		}
		return update_buffer(mem, data, size, offset);
	}

	bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                 size_t src_offset, size_t dst_offset) override
	{
		DeviceMemRecord* src_record = resolve_mem_record(src, "copy_buffer");
		DeviceMemRecord* dst_record = resolve_mem_record(dst, "copy_buffer");
		if (!src_record || !dst_record) return false;

		@autoreleasepool {
		std::lock_guard<std::mutex> order(m_order_mutex);
		id<MTLCommandBuffer> command_buffer = ordered_commands();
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
		commit_ordered(command_buffer);
		m_last_transfer = command_buffer;
		}
		return true;
	}

	bool zero_buffer(Buffer mem, size_t size, size_t offset) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "zero_buffer");
		if (!record) return false;

		@autoreleasepool {
		std::lock_guard<std::mutex> order(m_order_mutex);
		id<MTLCommandBuffer> command_buffer = ordered_commands();
		id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
		[blit fillBuffer:record->buffer range:NSMakeRange(offset, size) value:0];
		[blit endEncoding];
		commit_ordered(command_buffer);
		m_last_transfer = command_buffer;
		}
		return true;
	}

	void release_buffer(Buffer mem) override
	{
		if (!mem) return;
		DeviceMemRecord* record = resolve_mem_record(mem, "release_buffer");
		if (!record) return;
		if (record->sparse) {
			@autoreleasepool {
			uint64_t target = 0;
			{
				std::lock_guard<std::mutex> order(m_order_mutex);
				bool touched = false;
				for (size_t i = 0; i < record->sparse->committed.size(); ++i) {
					if (!record->sparse->committed[i])
						continue;
					if (!touched) {
						map_batch_begin();
						touched = true;
					}
					unmap_chunk(*record, i);
				}
				if (touched)
					target = map_batch_end();
			}
			if (target) {
				wait_mapping(target);
				release_empty_slabs();
			}
			}
		}
		if (record->shared)
			finish();
		m_total_allocated -= record->held();
		record->shared = false;
		record->buffer = nil;
		record->size = 0;
		record->sparse.reset();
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
