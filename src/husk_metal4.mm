#include "backend.h"
#include "husk_metal.h"
#include "platform.h"

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace husk {

#define HUSK_INFO(...)  log_info(__VA_ARGS__)
#define HUSK_ERROR(...) log_error(__VA_ARGS__)

/* Placement sparse: the reservation is divided into chunks, each chunk
   backed by one slot of a placement heap. Chunk size is the granule the
   pool commits; slab size is the heap husk allocates from the OS. */
static constexpr MTLSparsePageSize SPARSE_PAGE = MTLSparsePageSize256;
static constexpr size_t SPARSE_CHUNK_BYTES = 2u << 20;
static constexpr size_t SPARSE_SLAB_BYTES  = 64u << 20;

/* Argument-table capacity. 31 is the Metal ceiling; the busiest kernels bind
   ~29 (28 buffers plus the trailing constants), so it is headroom to spare. */
static constexpr NSUInteger MAX_BUFFER_BINDINGS = 31;

/* The address of a buffer's memory. Reading the property makes ARC
   autorelease the buffer. On a thread without an autorelease pool, a
   Python thread for example, it would stay allocated until the thread
   ends. */
static void* contents(id<MTLBuffer> buffer)
{
	@autoreleasepool {
		return buffer.contents;
	}
}

/* Host wait bound. A faulted or wedged queue never completes, so waits are
   bounded and past the deadline the work is treated as dead. Cold Metal 4
   pipeline finalisation can make a first dispatch take tens of seconds, so
   the default is generous; HUSK_WAIT_MS overrides it. */
static int wait_ms()
{
	static const int ms = [] {
		const char* env = getenv("HUSK_WAIT_MS");
		const int value = env ? atoi(env) : 0;
		return value > 0 ? value : 60000;
	}();
	return ms;
}

static bool metal4_available()
{
	if (@available(macOS 26.0, *))
		return true;
	return false;
}

static bool gpu_log_enabled()
{
	static const bool enabled = getenv("HUSK_GPU_LOG") != nullptr;
	return enabled;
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
			/* Metal reads these variables when the process first uses
			   it. Invalid accesses read as zero and are otherwise only
			   reported in the system log. */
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
			snprintf(info.version, sizeof(info.version), "Metal 4");
			info.type = DeviceType::GPU;
			info.global_mem_bytes = (size_t)device.recommendedMaxWorkingSetSize;
			info.max_alloc_bytes = (size_t)device.maxBufferLength;
			info.max_work_group_size = (size_t)device.maxThreadsPerThreadgroup.width;
			info.compute_units = 0;  /* not exposed by Metal */
			info.can_compile_source = true;
			info.supports_il = true;  /* metallib via load_program_il */
			info.unified_memory = device.hasUnifiedMemory;
			info.share_alignment = info.unified_memory ? (size_t)getpagesize() : 0;
			info.sparse_chunk_bytes = metal4_available() ? SPARSE_CHUNK_BYTES : 0;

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

/* A placement heap divided into chunk-sized slots. */
struct SparseSlab {
	id<MTLHeap> heap = nil;
	std::vector<uint8_t> used;
	size_t used_count = 0;
};

/* Commit state of a sparse buffer and, per chunk, the slab slot backing it. */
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

struct BufferRecord {
	id<MTLBuffer> buffer;
	size_t size;
	uint32_t generation;
	std::unique_ptr<SparseMapping> sparse;  /* null for ordinary buffers */
	bool shared = false;                    /* memory owned by the caller */

	/* Bytes counted in total_allocated; sparse storage is counted per slab. */
	size_t held() const { return sparse || shared ? 0 : size; }
};

/* Staged kernel arguments: buffer bindings by index, and by-value bytes
   packed into one trailing constants binding at dispatch. */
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
	bool zone_counters = false;
};

/* When pooled state is safe to reuse: the event its last commit
   signals and the value. An open context holds IN_USE_FENCE, which
   never passes; a fresh one has no event and passes at once. */
static constexpr uint64_t IN_USE_FENCE = ~(uint64_t)0;

struct Fence {
	id<MTLSharedEvent> event = nil;
	uint64_t value = 0;
};

static bool fence_passed(const Fence& f)
{
	return f.value != IN_USE_FENCE
		&& (!f.event || f.event.signaledValue >= f.value);
}

/* Released while GPU work may still read it; freed once every fence passes. */
struct Retired {
	id<MTLAllocation> allocation;
	std::vector<Fence> fences;
};

static bool retired_passed(const Retired& r)
{
	for (const Fence& f : r.fences)
		if (!fence_passed(f))
			return false;
	return true;
}

/* same-stream work orders across every stage the encoder carries */
static constexpr MTLStages STREAM_STAGES =
	MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure;

/* The display compositor cannot preempt inside a command buffer, so an
   open batch submits once it holds this many dispatches. */
static constexpr size_t BATCH_MAX_DISPATCHES = 8;

struct DispatchContext {
	id<MTL4CommandAllocator> allocator;
	id<MTL4CommandBuffer> command_buffer;
	Fence fence;
};

/* One dispatch's bindings: its argument table and by-value constants
   must stay stable until the dispatch executes, so these pool on the
   same fence rule. */
struct ArgContext {
	id<MTL4ArgumentTable> arg_table;
	id<MTLBuffer> constants;
	Fence fence;
};

/* A stream is a queue of its own: each commit waits for the stream's
   previous one, so a stream runs in order and streams overlap. Cross-
   stream order is the caller's events, and transfers and mappings on
   the device queue order after every stream. A stream's dispatches
   accumulate in one open command buffer and submit together on flush,
   finish, an event record, a transfer or a mapping, so a run of small
   kernels costs one commit. */
struct StreamState {
	id<MTL4CommandQueue> queue = nil;
	id<MTLSharedEvent> event = nil;   /* created on first dispatch */
	uint64_t counter = 0;
	std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> pending_waits;
	int open_ctx = -1;                /* m_ctx_pool index of the open buffer */
	id<MTL4ComputeCommandEncoder> encoder = nil;
	std::vector<uint32_t> open_args;  /* m_arg_pool indices bound in it */
	std::vector<id<MTLAllocation>> open_retired;  /* fenced at its submit */
	uint32_t generation = 0;
	bool alive = false;
};

struct EventRecord {
	id<MTLSharedEvent> event = nil;   /* nil = trivially complete */
	uint64_t value = 0;
	uint32_t generation = 0;
	bool alive = false;
};

/* GPU times of one committed buffer, written by its feedback handler.
   Zero until the buffer has run. */
struct CommitTiming {
	std::atomic<double> start{0.0};
	std::atomic<double> end{0.0};
};

struct PendingDispatch {
	std::shared_ptr<CommitTiming> timing;
	const char* kernel;
	uint64_t stream;
	uint64_t sequence;
	size_t work_offset;
	size_t work_size;
};

/* Names for MTL4CommandQueueErrorDomain codes. A GPU address fault is
   reported as a timeout on this API, so the name says so: the two are
   indistinguishable from the feedback alone. */
static const char* queue_error_name(NSInteger code)
{
	switch (code) {
	case 1: return "timeout or address fault";
	case 2: return "GPU access not permitted";
	case 3: return "out of memory";
	case 4: return "device removed";
	case 5: return "GPU access revoked after repeated faults";
	case 6: return "internal error";
	default: return "unknown error";
	}
}

class MetalDevice final : public BackendDevice, public metal::Context {
public:
	DeviceInfo device_info;
	id<MTLDevice> m_device = nil;
	/* The device queue: transfers and sparse mappings, ordered after
	   every stream. Streams carry their own queues. */
	id<MTL4CommandQueue> m_queue = nil;
	id<MTL4Compiler> m_compiler = nil;

	/* Serialises host-side device state — buffer/slab/context tables, the
	   residency set, and the queue's own enqueue order — because the pool
	   commits and writes tiles from worker threads while the frame thread
	   dispatches. It guards enqueue only; every blocking wait for the GPU
	   is taken outside it, so a commit never stalls a dispatch or wedges
	   the queue. Internal helpers run with it already held. */
	std::mutex m_mutex;

	/* Every buffer and heap bound by address must be resident; the set is
	   attached to the queue and re-committed when its membership changes. */
	id<MTLResidencySet> m_residency = nil;
	bool m_residency_dirty = false;

	/* The device queue's timeline: signalled after every transfer and
	   mapping. Streams wait on it before each commit, and retired
	   staging buffers reclaim by it. */
	id<MTLSharedEvent> m_timeline = nil;
	uint64_t m_timeline_value = 0;

	std::string m_program_dir;
	std::unordered_map<std::string, id<MTLLibrary>> m_programs;
	id<MTLBuffer> m_zone_counters = nil;

	std::vector<KernelRecord> m_kernels;                  /* id = index + 1 */
	std::deque<std::string> m_kernel_names;
	std::unordered_map<std::string, uint64_t> m_kernel_ids;

	std::vector<DispatchContext> m_ctx_pool;
	std::vector<ArgContext> m_arg_pool;

	std::vector<BufferRecord> m_mems;
	std::vector<uint32_t> m_free_mem_slots;
	std::vector<Retired> m_retired;
	size_t m_total_allocated = 0;

	size_t m_tile_bytes = 0;
	std::vector<SparseSlab> m_slabs;

	StreamState m_default_stream;
	std::vector<StreamState> m_streams;
	std::vector<uint32_t> m_free_stream_slots;
	std::vector<EventRecord> m_events;
	std::vector<uint32_t> m_free_event_slots;

	/* Dispatch profiling. */
	bool m_profiling = false;
	uint64_t m_prof_sequence = 0;
	double m_prof_base = 0.0;
	std::shared_ptr<CommitTiming> m_last_timing;
	std::deque<PendingDispatch> m_pending;
	bool m_prof_drop_logged = false;
	static constexpr size_t PROF_PENDING_CAP = 16384;

	bool initialize(id<MTLDevice> device)
	{
		if (!metal4_available()) {
			HUSK_ERROR("Metal backend requires Metal 4 (macOS 26 or later)");
			return false;
		}
		m_device = device;
		if (@available(macOS 26.0, *)) {
			m_queue = [device newMTL4CommandQueue];
			NSError* error = nil;
			m_compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new]
			                                         error:&error];
			if (!m_compiler)
				HUSK_ERROR("failed to create Metal 4 compiler: %s",
					error ? error.localizedDescription.UTF8String : "unknown error");
			MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
			m_residency = [device newResidencySetWithDescriptor:desc error:&error];
			if (m_residency)
				[m_queue addResidencySet:m_residency];
			m_tile_bytes = [device sparseTileSizeInBytesForSparsePageSize:SPARSE_PAGE];
			m_timeline = [device newSharedEvent];
			m_default_stream.queue = new_stream_queue();
		}
		if (!m_queue || !m_compiler || !m_residency || !m_timeline) {
			HUSK_ERROR("failed to create Metal 4 command queue objects");
			return false;
		}
		if (m_tile_bytes == 0 || SPARSE_CHUNK_BYTES % m_tile_bytes != 0)
			device_info.sparse_chunk_bytes = 0;
#ifdef HUSK_PROFILE
		m_zone_counters = [device newBufferWithLength:PROF_ZONE_COUNT * sizeof(unsigned)
			options:MTLResourceStorageModeShared];
		if (!m_zone_counters) {
			HUSK_ERROR("failed to create zone counter buffer");
			return false;
		}
		memset(contents(m_zone_counters), 0, PROF_ZONE_COUNT * sizeof(unsigned));
		residency_add(m_zone_counters);
#endif
		return true;
	}

	/* Command buffers do not retain their resources, so wait for pending
	   work before releasing them. If the GPU has hung, leak anything it
	   may still access. */
	void cleanup()
	{
		if (m_device)
			finish();
		if (fault()->raised())
			abandon_memory();
		release_extensions();
		m_pending.clear();
		m_default_stream = {};
		m_streams.clear();
		m_free_stream_slots.clear();
		m_events.clear();
		m_free_event_slots.clear();
		m_ctx_pool.clear();
		m_arg_pool.clear();
		m_mems.clear();
		m_free_mem_slots.clear();
		m_retired.clear();
		m_slabs.clear();
		m_residency = nil;
		m_timeline = nil;
		m_queue = nil;
		m_compiler = nil;
		m_total_allocated = 0;
		m_kernels.clear();
		m_kernel_ids.clear();
		m_programs.clear();
		m_zone_counters = nil;
		m_device = nil;
	}

	/* Encoders must be ended before they are released. */
	void close_unsubmitted(StreamState& s)
	{
		if (s.open_ctx < 0)
			return;
		if (@available(macOS 26.0, *)) {
			[s.encoder endEncoding];
			[m_ctx_pool[s.open_ctx].command_buffer endCommandBuffer];
		}
		s.encoder = nil;
		s.open_ctx = -1;
	}

	void abandon_memory()
	{
		close_unsubmitted(m_default_stream);
		for (StreamState& s : m_streams)
			close_unsubmitted(s);
		for (const BufferRecord& record : m_mems)
			if (record.buffer)
				(void)CFBridgingRetain(record.buffer);
		for (const Retired& retired : m_retired)
			(void)CFBridgingRetain(retired.allocation);
		for (const SparseSlab& slab : m_slabs)
			if (slab.heap)
				(void)CFBridgingRetain(slab.heap);
		for (const DispatchContext& ctx : m_ctx_pool)
			(void)CFBridgingRetain(ctx.allocator);
		for (const ArgContext& ctx : m_arg_pool) {
			(void)CFBridgingRetain(ctx.arg_table);
			(void)CFBridgingRetain(ctx.constants);
		}
		if (m_zone_counters)
			(void)CFBridgingRetain(m_zone_counters);
		(void)CFBridgingRetain(m_residency);
	}

	/* ---- Residency ---- */

	void residency_add(id<MTLAllocation> allocation) override
	{
		if (@available(macOS 26.0, *)) {
			[m_residency addAllocation:allocation];
			m_residency_dirty = true;
		}
	}

	void residency_remove(id<MTLAllocation> allocation) override
	{
		if (@available(macOS 26.0, *)) {
			[m_residency removeAllocation:allocation];
			m_residency_dirty = true;
		}
	}

	/* Apply pending membership changes before the queue reads the set. */
	void residency_flush()
	{
		if (!m_residency_dirty)
			return;
		if (@available(macOS 26.0, *)) {
			[m_residency commit];
			[m_residency requestResidency];
		}
		m_residency_dirty = false;
	}

	/* ---- Timeline and reclaim ---- */

	bool timeline_passed(uint64_t value) const
	{
		return m_timeline.signaledValue >= value;
	}

	void reclaim_retired()
	{
		if (fault()->raised())
			return;
		size_t kept = 0;
		for (Retired& r : m_retired) {
			if (retired_passed(r)) {
				residency_remove(r.allocation);
				r.allocation = nil;
				continue;
			}
			m_retired[kept++] = r;
		}
		m_retired.resize(kept);
	}

	/* m_mutex held. For allocations only the device queue touched. */
	void retire_on_timeline(id<MTLAllocation> allocation)
	{
		m_retired.push_back(Retired{ allocation, { Fence{ m_timeline, m_timeline_value } } });
	}

	/* m_mutex held, streams submitted. For allocations any stream may
	   have read: behind every stream's last commit and the timeline. */
	void retire_everywhere(id<MTLAllocation> allocation)
	{
		Retired r{ allocation, { Fence{ m_timeline, m_timeline_value } } };
		r.fences.push_back(Fence{ m_default_stream.event, m_default_stream.counter });
		for (const StreamState& st : m_streams)
			if (st.alive)
				r.fences.push_back(Fence{ st.event, st.counter });
		m_retired.push_back(std::move(r));
	}

	/* ---- Program loading ---- */

	id<MTLLibrary> build_source(const std::string& name, const std::string& source)
	{
		const CompileTimer timer("program", name);
		@autoreleasepool {
		NSError* error = nil;
		MTLCompileOptions* options = [MTLCompileOptions new];
		if (@available(macOS 15.0, *))
			options.mathMode = MTLMathModeSafe;
		id<MTLLibrary> library = [m_device
			newLibraryWithSource:@(source.c_str()) options:options error:&error];
		if (!library) {
			HUSK_ERROR("kernel compile failed:\n%s",
				error ? error.localizedDescription.UTF8String : "unknown error");
			return nil;
		}
		if (error)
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
		if (!library)
			HUSK_ERROR("metallib load failed: %s",
				error ? error.localizedDescription.UTF8String : "unknown error");
		return library;
	}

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
				note_translation(name, read_file_string(stem + ".metal"));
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
		id<MTLLibrary> library = build_source(name, source);
		if (!library) return false;
		note_translation(name, source);
		m_programs[name] = library;
		HUSK_INFO("compiled program: %s", name.c_str());
		return true;
	}

	void install_program(const std::string& name, id<MTLLibrary> library)
	{
		m_programs[name] = library;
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
				note_translation(desc.name, desc.msl);
		}
		if (!library && desc.msl) {
			library = build_source(desc.name, desc.msl);
			if (library)
				note_translation(desc.name, desc.msl);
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
		if (![program_it->second.functionNames containsObject:@(kernel_name.c_str())]) {
			HUSK_ERROR("kernel '%s' not found in program '%s'",
				kernel_name.c_str(), program_name.c_str());
			return {};
		}
		id<MTLComputePipelineState> pipeline = nil;
		if (@available(macOS 26.0, *)) {
			MTL4LibraryFunctionDescriptor* fn = [MTL4LibraryFunctionDescriptor new];
			fn.library = program_it->second;
			fn.name = @(kernel_name.c_str());
			MTL4ComputePipelineDescriptor* desc = [MTL4ComputePipelineDescriptor new];
			desc.computeFunctionDescriptor = fn;
			NSError* error = nil;
			const CompileTimer timer("kernel", full_name);
			pipeline = [m_compiler newComputePipelineStateWithDescriptor:desc
			                                         compilerTaskOptions:nil
			                                                       error:&error];
			if (!pipeline) {
				HUSK_ERROR("pipeline creation failed for '%s': %s", full_name.c_str(),
					error ? error.localizedDescription.UTF8String : "unknown error");
				return {};
			}
		}

		if (gpu_log_enabled())
			HUSK_INFO("%s: pipeline max threads %lu, execution width %lu",
				full_name.c_str(),
				(unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
				(unsigned long)pipeline.threadExecutionWidth);

		m_kernels.push_back(KernelRecord{ pipeline, {}, full_name,
			takes_zone_counters(program_name) });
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

	id<MTL4CommandQueue> new_stream_queue()
	{
		id<MTL4CommandQueue> queue = nil;
		if (@available(macOS 26.0, *)) {
			queue = [m_device newMTL4CommandQueue];
			if (queue && m_residency)
				[queue addResidencySet:m_residency];
		}
		return queue;
	}

	/* m_mutex held. Order the device queue after every stream's
	   committed work and after its own. */
	void device_queue_wait_streams()
	{
		if (@available(macOS 26.0, *)) {
			if (m_default_stream.event && m_default_stream.counter > 0)
				[m_queue waitForEvent:m_default_stream.event
				                value:m_default_stream.counter];
			for (const StreamState& st : m_streams)
				if (st.alive && st.event && st.counter > 0)
					[m_queue waitForEvent:st.event value:st.counter];
			if (m_timeline_value > 0)
				[m_queue waitForEvent:m_timeline value:m_timeline_value];
		}
	}

	/* ---- Dispatch contexts ---- */

	/* A context whose last work has completed, else a fresh one. */
	int acquire_context()
	{
		for (size_t i = 0; i < m_ctx_pool.size(); ++i) {
			DispatchContext& ctx = m_ctx_pool[i];
			if (!fence_passed(ctx.fence))
				continue;
			if (@available(macOS 26.0, *))
				[ctx.allocator reset];
			ctx.fence.value = IN_USE_FENCE;
			return (int)i;
		}
		DispatchContext ctx;
		ctx.fence.value = IN_USE_FENCE;
		if (@available(macOS 26.0, *)) {
			ctx.allocator = [m_device newCommandAllocator];
			ctx.command_buffer = [m_device newCommandBuffer];
		}
		m_ctx_pool.push_back(ctx);
		return (int)m_ctx_pool.size() - 1;
	}

	uint32_t acquire_args()
	{
		for (size_t i = 0; i < m_arg_pool.size(); ++i) {
			ArgContext& a = m_arg_pool[i];
			if (fence_passed(a.fence)) {
				a.fence.value = IN_USE_FENCE;
				return (uint32_t)i;
			}
		}
		ArgContext a;
		a.fence.value = IN_USE_FENCE;
		if (@available(macOS 26.0, *)) {
			MTL4ArgumentTableDescriptor* desc = [MTL4ArgumentTableDescriptor new];
			desc.maxBufferBindCount = MAX_BUFFER_BINDINGS;
			NSError* error = nil;
			a.arg_table = [m_device newArgumentTableWithDescriptor:desc error:&error];
			if (!a.arg_table)
				HUSK_ERROR("failed to create argument table: %s",
					error ? error.localizedDescription.UTF8String : "unknown error");
			a.constants = [m_device newBufferWithLength:4096
				options:MTLResourceStorageModeShared];
			residency_add(a.constants);
		}
		m_arg_pool.push_back(a);
		return (uint32_t)m_arg_pool.size() - 1;
	}

	/* Commit on the stream's queue behind the stream's previous commit
	   and every transfer, or on the device queue behind every stream;
	   signal the stream event or the timeline after. The feedback
	   handler reports GPU errors always and timing under the log, the
	   way the classic completion handler did. */
	Fence commit_context(DispatchContext* ctx, StreamState* s, std::string label)
	{
		Fence fence;
		if (@available(macOS 26.0, *)) {
			MTL4CommitOptions* options = [MTL4CommitOptions new];
			const bool log = gpu_log_enabled();
			if (log)
				HUSK_INFO("submit: %s", label.c_str());
			std::shared_ptr<CommitTiming> timing;
			if (m_profiling) {
				timing = std::make_shared<CommitTiming>();
				m_last_timing = timing;
			}
			const std::shared_ptr<Fault> fault = this->fault();
			[options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
				if (timing) {
					timing->start.store(feedback.GPUStartTime);
					timing->end.store(feedback.GPUEndTime);
				}
				if (feedback.error)
					fault->raise(label + ": " + queue_error_name(feedback.error.code));
				if (feedback.error)
					HUSK_ERROR("%s: command buffer failed: %s (%s code %ld, %.1f ms gpu)",
						label.c_str(), queue_error_name(feedback.error.code),
						feedback.error.domain.UTF8String, (long)feedback.error.code,
						(feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0);
				else if (log)
					HUSK_INFO("%s: %.1f ms gpu", label.c_str(),
						(feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0);
			}];
			if (s) {
				if (s->counter > 0)
					[s->queue waitForEvent:s->event value:s->counter];
				if (m_timeline_value > 0)
					[s->queue waitForEvent:m_timeline value:m_timeline_value];
				[s->queue commit:&ctx->command_buffer count:1 options:options];
				[s->queue signalEvent:s->event value:++s->counter];
				fence.event = s->event;
				fence.value = s->counter;
			} else {
				device_queue_wait_streams();
				[m_queue commit:&ctx->command_buffer count:1 options:options];
				[m_queue signalEvent:m_timeline value:++m_timeline_value];
				fence.event = m_timeline;
				fence.value = m_timeline_value;
			}
		}
		ctx->fence = fence;
		return fence;
	}

	/* m_mutex held. Close and commit the stream's open buffer. */
	void submit_stream(StreamState& s, const char* label)
	{
		if (s.open_ctx < 0 || fault()->raised())
			return;
		DispatchContext* ctx = &m_ctx_pool[s.open_ctx];
		if (@available(macOS 26.0, *)) {
			[s.encoder endEncoding];
			[ctx->command_buffer endCommandBuffer];
		}
		s.encoder = nil;
		s.open_ctx = -1;
		residency_flush();
		const Fence fence = commit_context(ctx, &s, label);
		for (uint32_t i : s.open_args)
			m_arg_pool[i].fence = fence;
		s.open_args.clear();
		for (id<MTLAllocation> allocation : s.open_retired)
			m_retired.push_back(Retired{ allocation, { fence } });
		s.open_retired.clear();
	}

	/* m_mutex held. A queue wait gates every later commit on the
	   stream, the open buffer's included. */
	id<MTL4ComputeCommandEncoder> open_encoder(StreamState& s)
	{
		if (@available(macOS 26.0, *)) {
			for (const auto& wait : s.pending_waits)
				[s.queue waitForEvent:wait.first value:wait.second];
			s.pending_waits.clear();
			if (s.open_ctx < 0) {
				s.open_ctx = acquire_context();
				DispatchContext* ctx = &m_ctx_pool[s.open_ctx];
				[ctx->command_buffer beginCommandBufferWithAllocator:ctx->allocator];
				[ctx->command_buffer useResidencySet:m_residency];
				s.encoder = [ctx->command_buffer computeCommandEncoder];
			} else {
				[s.encoder barrierAfterEncoderStages:STREAM_STAGES
				                 beforeEncoderStages:STREAM_STAGES
				                   visibilityOptions:MTL4VisibilityOptionDevice];
			}
		}
		return s.encoder;
	}

	/* m_mutex held. Transfers, mappings, waits and buffer retirement
	   order against committed work only, so open work goes first. */
	void submit_all_streams()
	{
		submit_stream(m_default_stream, "batch");
		for (StreamState& s : m_streams)
			if (s.alive)
				submit_stream(s, "batch");
	}

	/* ---- BackendDevice ---- */

	~MetalDevice() override { cleanup(); }

	const DeviceInfo& info() const override { return device_info; }

	void set_program_directory(const char* path) override
	{
		std::string dir = path ? path : "";
		if (!dir.empty() && std::filesystem::path(dir).is_relative())
			dir = platform::module_directory() + "/" + dir;
		m_program_dir = dir;
	}

	bool compile_program(const char* name, const char* source) override
	{
		id<MTLLibrary> library = build_source(name, source);
		if (!library) return false;
		note_translation(name, source);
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
		BufferRecord* mem_record = resolve_mem_record(mem, "set_mem_arg");
		if (!mem_record) return false;
		stage_arg(*record, arg_index, mem_record->buffer, nullptr, 0, 0);
		arg_index++;
		return true;
	}

	/* The render thread has no autorelease pool of its own, so transient
	   Metal objects are drained per call. */
	bool run_kernel(Kernel kernel, unsigned work_dim,
	                const size_t* global_work_size,
	                const size_t* local_work_size,
	                const size_t* global_work_offset,
	                Stream stream) override
	{
		return dispatch(kernel, work_dim, global_work_size, local_work_size,
		                global_work_offset, stream, 0);
	}

	bool run_kernel_indirect(Kernel kernel, unsigned work_dim,
	                         Buffer args, size_t offset,
	                         const size_t* max_global_work_size,
	                         const size_t* local_work_size,
	                         Stream stream) override
	{
		BufferRecord* mem = resolve_mem_record(args, "run_kernel_indirect");
		if (!mem || !local_work_size) return false;
		return dispatch(kernel, work_dim, max_global_work_size, local_work_size,
		                nullptr, stream, mem->buffer.gpuAddress + offset);
	}

	size_t kernel_max_local_size(Kernel kernel) override
	{
		KernelRecord* record = resolve_kernel(kernel, "kernel_max_local_size");
		if (!record) return 0;
		return (size_t)record->pipeline.maxTotalThreadsPerThreadgroup;
	}

	/* indirect: GPU address of the threadgroup counts, 0 for a direct
	   dispatch of global_work_size. */
	bool dispatch(Kernel kernel, unsigned work_dim,
	              const size_t* global_work_size,
	              const size_t* local_work_size,
	              const size_t* global_work_offset,
	              Stream stream, MTLGPUAddress indirect)
	{
		KernelRecord* record = resolve_kernel(kernel, "run_kernel");
		if (!record) return false;
		StreamState* s = resolve_stream(stream, "run_kernel");
		if (!s) return false;
		if (!s->event)
			s->event = [m_device newSharedEvent];

		@autoreleasepool {
		std::lock_guard<std::mutex> lock(m_mutex);
		reclaim_retired();

		id<MTL4ComputeCommandEncoder> encoder = open_encoder(*s);
		const uint32_t arg_index = acquire_args();
		ArgContext* ctx = &m_arg_pool[arg_index];
		s->open_args.push_back(arg_index);
		if (@available(macOS 26.0, *)) {
			[encoder setComputePipelineState:record->pipeline];
			[encoder setArgumentTable:ctx->arg_table];
		}

		unsigned slot = 0;
		std::vector<unsigned char> value_args;
		for (const StagedArg& arg : record->args) {
			if (arg.buffer) {
				if (@available(macOS 26.0, *))
					[ctx->arg_table setAddress:arg.buffer.gpuAddress atIndex:slot];
				slot++;
				continue;
			}
			const size_t align = arg.align ? arg.align
				: arg.bytes.empty() ? 1
				: arg.bytes.size() < 16 ? arg.bytes.size() : 16;
			value_args.resize((value_args.size() + align - 1) / align * align, 0);
			value_args.insert(value_args.end(), arg.bytes.begin(), arg.bytes.end());
		}
		if (record->zone_counters) {
			if (@available(macOS 26.0, *))
				[ctx->arg_table setAddress:m_zone_counters.gpuAddress atIndex:slot];
			slot++;
		}

		uint32_t offset[4] = {};
		for (unsigned d = 0; global_work_offset && d < work_dim; ++d)
			offset[d] = (uint32_t)global_work_offset[d];
		value_args.resize((value_args.size() + 15) / 16 * 16, 0);
		value_args.insert(value_args.end(),
			(const unsigned char*)offset, (const unsigned char*)offset + sizeof(offset));
		if (value_args.size() > 4096) {
			HUSK_ERROR("run_kernel: %s constants %zu exceed 4096 bytes",
				record->name.c_str(), value_args.size());
			return false;
		}
		memcpy(contents(ctx->constants), value_args.data(), value_args.size());
		if (@available(macOS 26.0, *))
			[ctx->arg_table setAddress:ctx->constants.gpuAddress atIndex:slot];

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
		} else {
			const NSUInteger max_threads = record->pipeline.maxTotalThreadsPerThreadgroup;
			threadgroup = work_dim == 1 ? MTLSizeMake(256, 1, 1) : MTLSizeMake(16, 16, 1);
			while (threadgroup.width * threadgroup.height > max_threads) {
				if (threadgroup.height > threadgroup.width / 2)
					threadgroup.height = threadgroup.height > 1 ? threadgroup.height / 2 : 1;
				else
					threadgroup.width /= 2;
			}
		}

		if (@available(macOS 26.0, *)) {
			if (indirect)
				[encoder dispatchThreadgroupsWithIndirectBuffer:indirect
				                         threadsPerThreadgroup:threadgroup];
			else
				[encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
		}
		/* Completion is tracked per command buffer, so profiled and
		   logged dispatches submit alone. */
		if (m_profiling || gpu_log_enabled()) {
			submit_stream(*s, record->name.c_str());
			if (m_profiling)
				note_dispatch(kernel, stream,
					work_dim, global_work_size, global_work_offset);
		} else if (s->open_args.size() >= BATCH_MAX_DISPATCHES) {
			submit_stream(*s, "batch");
		}
		}
		return true;
	}

	/* ---- metal::Context ---- */

	void* native() override { return static_cast<metal::Context*>(this); }

	id<MTLDevice> device() override { return m_device; }

	id<MTLBuffer> buffer(Buffer handle) override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		BufferRecord* record = resolve_mem_record(handle, "buffer");
		return record ? record->buffer : nil;
	}

	bool encode(Stream stream, void (^body)(id<MTL4ComputeCommandEncoder>)) override
	{
		StreamState* s = resolve_stream(stream, "encode");
		if (!s) return false;
		if (!s->event)
			s->event = [m_device newSharedEvent];
		@autoreleasepool {
		std::lock_guard<std::mutex> lock(m_mutex);
		reclaim_retired();
		body(open_encoder(*s));
		}
		return true;
	}

	void retire(Stream stream, id<MTLAllocation> allocation) override
	{
		StreamState* s = stream ? resolve_stream(stream, "retire") : nullptr;
		std::lock_guard<std::mutex> lock(m_mutex);
		if (!s) {
			submit_all_streams();
			retire_everywhere(allocation);
		} else if (s->open_ctx >= 0) {
			s->open_retired.push_back(allocation);
		} else {
			m_retired.push_back(Retired{ allocation, { Fence{ s->event, s->counter } } });
		}
	}

	/* Submit the stream's open work, then block until it completes. */
	void wait_stream_submitted(StreamState& s)
	{
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			submit_stream(s, "batch");
		}
		wait_shared_event(s.event, s.counter);
	}

	/* m_mutex held; follows the dispatch's own submit. */
	void note_dispatch(Kernel kernel, Stream stream, unsigned work_dim,
	                   const size_t* global_work_size,
	                   const size_t* global_work_offset)
	{
		if (!m_last_timing)
			return;
		if (m_pending.size() >= PROF_PENDING_CAP) {
			if (!m_prof_drop_logged) {
				HUSK_ERROR("dispatch profiling: pending cap reached, dropping oldest");
				m_prof_drop_logged = true;
			}
			m_pending.pop_front();
		}
		size_t work_size = 1;
		for (unsigned d = 0; d < work_dim; ++d)
			work_size *= global_work_size[d];
		m_pending.push_back(PendingDispatch{
			std::move(m_last_timing), m_kernel_names[kernel.id - 1].c_str(),
			stream.id, m_prof_sequence++,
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
		memcpy(out, contents(m_zone_counters), (size_t)n * sizeof(unsigned));
		memset(contents(m_zone_counters), 0, PROF_ZONE_COUNT * sizeof(unsigned));
		return true;
	}

	int drain_dispatch_records(DispatchRecord* out, int capacity) override
	{
		/* Profiled dispatches commit alone, so a buffer's feedback times
		   are the dispatch's. */
		int count = 0;
		for (size_t i = 0; i < m_pending.size() && count < capacity; ) {
			PendingDispatch& pending = m_pending[i];
			const double end = pending.timing->end.load();
			if (end == 0.0) {
				++i;
				continue;
			}
			const double start = pending.timing->start.load();
			if (m_prof_base == 0.0)
				m_prof_base = start;
			DispatchRecord& record = out[count++];
			record.kernel = pending.kernel;
			record.stream = pending.stream;
			record.sequence = pending.sequence;
			record.work_offset = pending.work_offset;
			record.work_size = pending.work_size;
			record.queue_ns = 0;
			record.start_ns = (uint64_t)((start - m_prof_base) * 1e9);
			record.end_ns = (uint64_t)((end - m_prof_base) * 1e9);
			m_pending.erase(m_pending.begin() + (long)i);
		}
		return count;
	}

	/* ---- Streams and events ---- */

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

	void wait_shared_event(id<MTLSharedEvent> event, uint64_t value)
	{
		/* poll, so that a fault reported during the wait ends it */
		static constexpr int STEP_MS = 100;
		if (!event)
			return;
		for (int waited = 0; !fault()->raised(); waited += STEP_MS) {
			if ([event waitUntilSignaledValue:value timeoutMS:STEP_MS])
				return;
			if (waited < wait_ms())
				continue;
			HUSK_ERROR("device work did not complete within %d ms", wait_ms());
			fault()->raise("work did not complete");
		}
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
		m_streams[slot].queue = new_stream_queue();
		m_streams[slot].pending_waits.clear();
		return { ((uint64_t)m_streams[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	void release_stream(Stream stream) override
	{
		if (!stream) return;
		StreamState* s = resolve_stream(stream, "release_stream");
		if (!s) return;
		wait_stream_submitted(*s);
		s->alive = false;
		s->event = nil;
		s->queue = nil;
		s->pending_waits.clear();
		s->generation++;
		m_free_stream_slots.push_back((uint32_t)(stream.id & 0xffffffffu) - 1);
	}

	Event record_event(Stream stream) override
	{
		StreamState* s = resolve_stream(stream, "record_event");
		if (!s) return {};
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			submit_stream(*s, "batch");
		}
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
		wait_stream_submitted(*s);
	}

	/* ---- Buffers ---- */

	Buffer store_mem(id<MTLBuffer> buffer, size_t size, SparseMapping* sparse = nullptr,
	                 bool shared = false)
	{
		uint32_t slot;
		if (!m_free_mem_slots.empty()) {
			slot = m_free_mem_slots.back();
			m_free_mem_slots.pop_back();
			m_mems[slot].buffer = buffer;
			m_mems[slot].size = size;
		} else {
			m_mems.push_back(BufferRecord{ buffer, size, 0, nullptr, false });
			slot = (uint32_t)m_mems.size() - 1;
		}
		m_mems[slot].sparse.reset(sparse);
		m_mems[slot].shared = shared;
		m_total_allocated += m_mems[slot].held();
		residency_add(buffer);
		return { ((uint64_t)m_mems[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	/* Returns null for an invalid handle. */
	BufferRecord* find_mem_record(Buffer handle)
	{
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_mems.size() ||
		    !m_mems[slot - 1].buffer || m_mems[slot - 1].generation != generation)
			return nullptr;
		return &m_mems[slot - 1];
	}

	/* Like the above, but logs an error. */
	BufferRecord* resolve_mem_record(Buffer handle, const char* operation)
	{
		BufferRecord* record = find_mem_record(handle);
		if (!record)
			HUSK_ERROR("%s: invalid buffer handle %llu",
				operation, (unsigned long long)handle.id);
		return record;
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
		/* Shared buffers page in lazily; taking those faults on the GPU
		   stalls the queue, so touch the pages from the CPU up front —
		   before publishing the handle, so no lock is held over the memset. */
		memset(contents(buffer), 0, size);
		std::lock_guard<std::mutex> lock(m_mutex);
		return store_mem(buffer, size);
	}

	Buffer write_buffer(const void* data, size_t size, MemFlag flags) override
	{
		const Buffer handle = create_buffer(size, flags);
		if (!handle) return {};
		std::lock_guard<std::mutex> lock(m_mutex);
		memcpy(contents(resolve_mem_record(handle, "write_buffer")->buffer), data, size);
		return handle;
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
		std::lock_guard<std::mutex> lock(m_mutex);
		return store_mem(buffer, size, nullptr, true);
	}

	void* host_pointer(Buffer mem) override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		BufferRecord* record = resolve_mem_record(mem, "host_pointer");
		return record && !record->sparse ? contents(record->buffer) : nullptr;
	}

	void read_buffer(Buffer mem, void* data, size_t size) override
	{
		id<MTLBuffer> buffer = nil;
		bool is_sparse = false;
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			BufferRecord* record = resolve_mem_record(mem, "read_buffer");
			if (!record) return;
			buffer = record->buffer;
			is_sparse = record->sparse != nullptr;
		}
		/* Shared storage: the bytes are host-visible once the default
		   stream's work has landed. Wait with no lock held. */
		wait_stream_submitted(m_default_stream);
		if (is_sparse) {
			read_sparse(buffer, data, size);
			return;
		}
		memcpy(data, contents(buffer), size);
	}

	/* Encode a copy or fill on its own command buffer on the device
	   queue, ordered after every stream. Returns the timeline value the
	   copy completes at. */
	uint64_t encode_blit(void (^body)(id<MTL4ComputeCommandEncoder>))
	{
		reclaim_retired();
		submit_all_streams();
		DispatchContext* ctx = &m_ctx_pool[acquire_context()];
		residency_flush();
		if (@available(macOS 26.0, *)) {
			[ctx->command_buffer beginCommandBufferWithAllocator:ctx->allocator];
			[ctx->command_buffer useResidencySet:m_residency];
			id<MTL4ComputeCommandEncoder> encoder = [ctx->command_buffer computeCommandEncoder];
			body(encoder);
			[encoder endEncoding];
			[ctx->command_buffer endCommandBuffer];
		}
		return commit_context(ctx, nullptr, "blit").value;
	}

	void read_sparse(id<MTLBuffer> src, void* data, size_t size)
	{
		@autoreleasepool {
		id<MTLBuffer> staging = [m_device newBufferWithLength:size
			options:MTLResourceStorageModeShared];
		uint64_t fence;
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			residency_add(staging);
			fence = encode_blit(^(id<MTL4ComputeCommandEncoder> enc) {
				[enc copyFromBuffer:src sourceOffset:0 toBuffer:staging
				        destinationOffset:0 size:size];
			});
		}
		wait_shared_event(m_timeline, fence);
		memcpy(data, contents(staging), size);
		std::lock_guard<std::mutex> lock(m_mutex);
		retire_on_timeline(staging);
		}
	}

	bool update_buffer(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		if (!update_buffer_async(mem, data, size, offset))
			return false;
		finish_transfers();
		return true;
	}

	bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		id<MTLBuffer> dst = nil;
		bool is_sparse = false;
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			BufferRecord* record = resolve_mem_record(mem, "update_buffer_async");
			if (!record) return false;
			dst = record->buffer;
			is_sparse = record->sparse != nullptr;
		}
		if (!is_sparse) {
			/* Shared storage: order behind prior work, then write on the
			   host with no lock held. */
			finish_transfers();
			memcpy((unsigned char*)contents(dst) + offset, data, size);
			return true;
		}
		@autoreleasepool {
		id<MTLBuffer> staging = [m_device newBufferWithBytes:data length:size
			options:MTLResourceStorageModeShared];
		std::lock_guard<std::mutex> lock(m_mutex);
		residency_add(staging);
		encode_blit(^(id<MTL4ComputeCommandEncoder> enc) {
			[enc copyFromBuffer:staging sourceOffset:0 toBuffer:dst
			        destinationOffset:offset size:size];
		});
		/* The staging buffer must outlive the copy; retire it. */
		retire_on_timeline(staging);
		}
		return true;
	}

	bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                 size_t src_offset, size_t dst_offset) override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		BufferRecord* src_record = resolve_mem_record(src, "copy_buffer");
		BufferRecord* dst_record = resolve_mem_record(dst, "copy_buffer");
		if (!src_record || !dst_record) return false;
		id<MTLBuffer> s = src_record->buffer;
		id<MTLBuffer> d = dst_record->buffer;
		encode_blit(^(id<MTL4ComputeCommandEncoder> enc) {
			[enc copyFromBuffer:s sourceOffset:src_offset toBuffer:d
			        destinationOffset:dst_offset size:size];
		});
		return true;
	}

	bool zero_buffer(Buffer mem, size_t size, size_t offset) override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		BufferRecord* record = resolve_mem_record(mem, "zero_buffer");
		if (!record) return false;
		id<MTLBuffer> b = record->buffer;
		encode_blit(^(id<MTL4ComputeCommandEncoder> enc) {
			[enc fillBuffer:b range:NSMakeRange(offset, size) value:0];
		});
		return true;
	}

	bool is_shared(Buffer mem)
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		const BufferRecord* record = find_mem_record(mem);
		return record && record->shared;
	}

	void release_buffer(Buffer mem) override
	{
		if (!mem) return;
		if (is_shared(mem)) {
			finish();   /* the caller may reuse the memory after this returns */
			if (fault()->raised())
				HUSK_ERROR("release_buffer: the device failed and may still use the shared "
					"memory; do not free it");
		}
		std::lock_guard<std::mutex> lock(m_mutex);
		submit_all_streams();
		BufferRecord* record = resolve_mem_record(mem, "release_buffer");
		if (!record) return;
		if (record->sparse) {
			device_queue_wait_streams();
			for (size_t i = 0; i < record->sparse->committed.size(); ++i)
				if (record->sparse->committed[i])
					unmap_chunk(*record, i);
			mappings_done();
			release_empty_slabs();
		}
		retire_everywhere(record->buffer);
		m_total_allocated -= record->held();
		record->buffer = nil;
		record->size = 0;
		record->sparse.reset();
		record->generation++;
		m_free_mem_slots.push_back((uint32_t)(mem.id & 0xffffffffu) - 1);
	}

	size_t total_allocated() const override { return m_total_allocated; }

	size_t buffer_size(Buffer mem) override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		const BufferRecord* record = find_mem_record(mem);
		return record ? record->size : 0;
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

	BufferRecord* resolve_sparse(Buffer mem, size_t offset, size_t size,
	                             size_t* first, size_t* end, const char* operation)
	{
		BufferRecord* record = resolve_mem_record(mem, operation);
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
		residency_add(heap);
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

	/* m_mutex held. Mapping operations ran on the device queue; stamp
	   the timeline so every stream's next commit orders after them. */
	void mappings_done()
	{
		if (@available(macOS 26.0, *))
			[m_queue signalEvent:m_timeline value:++m_timeline_value];
	}

	void map_chunk(BufferRecord& record, size_t i, uint32_t slab_index, uint32_t slot)
	{
		SparseSlab& slab = m_slabs[slab_index];
		const size_t tiles = SPARSE_CHUNK_BYTES / m_tile_bytes;
		if (@available(macOS 26.0, *)) {
			MTL4UpdateSparseBufferMappingOperation op;
			op.mode = MTLSparseTextureMappingModeMap;
			op.bufferRange = NSMakeRange(i * tiles, tiles);
			op.heapOffset = (size_t)slot * tiles;
			[m_queue updateBufferMappings:record.buffer heap:slab.heap operations:&op count:1];
		}
		slab.used[slot] = 1;
		slab.used_count++;
		record.sparse->committed[i] = 1;
		record.sparse->slab[i] = slab_index;
		record.sparse->slot[i] = slot;
	}

	void unmap_chunk(BufferRecord& record, size_t i)
	{
		SparseSlab& slab = m_slabs[record.sparse->slab[i]];
		const size_t tiles = SPARSE_CHUNK_BYTES / m_tile_bytes;
		if (@available(macOS 26.0, *)) {
			MTL4UpdateSparseBufferMappingOperation op;
			op.mode = MTLSparseTextureMappingModeUnmap;
			op.bufferRange = NSMakeRange(i * tiles, tiles);
			op.heapOffset = 0;
			[m_queue updateBufferMappings:record.buffer heap:nil operations:&op count:1];
		}
		slab.used[record.sparse->slot[i]] = 0;
		slab.used_count--;
		record.sparse->committed[i] = 0;
	}

	/* Free slabs whose chunks are all unmapped; the heap is retired so any
	   mapping still referencing it drains first. */
	void release_empty_slabs()
	{
		for (SparseSlab& slab : m_slabs) {
			if (!slab.heap || slab.used_count > 0)
				continue;
			retire_everywhere(slab.heap);
			slab.heap = nil;
			m_total_allocated -= SPARSE_SLAB_BYTES;
		}
	}

	bool commit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		std::lock_guard<std::mutex> lock(m_mutex);
		submit_all_streams();
		BufferRecord* record = resolve_sparse(mem, offset, size, &first, &end, "commit_buffer");
		if (!record) return false;
		device_queue_wait_streams();
		bool ok = true;
		for (size_t i = first; ok && i < end; ++i) {
			if (record->sparse->committed[i])
				continue;
			uint32_t slab_index, slot;
			ok = acquire_slot(&slab_index, &slot);
			if (ok)
				map_chunk(*record, i, slab_index, slot);
		}
		mappings_done();
		return ok;
	}

	bool decommit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		std::lock_guard<std::mutex> lock(m_mutex);
		submit_all_streams();
		BufferRecord* record = resolve_sparse(mem, offset, size, &first, &end, "decommit_buffer");
		if (!record) return false;
		device_queue_wait_streams();
		for (size_t i = first; i < end; ++i)
			if (record->sparse->committed[i])
				unmap_chunk(*record, i);
		mappings_done();
		release_empty_slabs();
		return true;
	}

	size_t committed_bytes(Buffer mem) override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		BufferRecord* record = resolve_mem_record(mem, "committed_bytes");
		return record && record->sparse ? record->sparse->committed_bytes() : 0;
	}

	/* ---- Completion ---- */

	void flush() override
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		submit_all_streams();
	}

	/* Submit open work and snapshot the timeline under the lock; wait
	   with it released so a worker's commit is never blocked behind a
	   frame-thread wait. */
	uint64_t timeline_target()
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		submit_all_streams();
		return m_timeline_value;
	}

	/* Every stream's work and every transfer. */
	void finish() override
	{
		std::vector<Fence> fences;
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			submit_all_streams();
			fences.push_back(Fence{ m_default_stream.event, m_default_stream.counter });
			for (const StreamState& st : m_streams)
				if (st.alive)
					fences.push_back(Fence{ st.event, st.counter });
			fences.push_back(Fence{ m_timeline, m_timeline_value });
		}
		for (const Fence& f : fences)
			wait_shared_event(f.event, f.value);
		std::lock_guard<std::mutex> lock(m_mutex);
		reclaim_retired();
	}

	void finish_transfers() override
	{
		wait_shared_event(m_timeline, timeline_target());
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
