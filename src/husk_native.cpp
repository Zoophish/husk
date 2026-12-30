/* native backend. Kernels are native code, compiled into the application or
   loaded from a program directory. Tests compare the other backends with
   this one, so it favours clarity over speed. Dispatches and transfers
   complete before the call returns, so streams and events need no
   synchronisation. */

#include "backend.h"
#include "husk_native.h"
#include "platform.h"
#include "../tools/native_abi.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace husk {

#define HUSK_INFO(...)  log_info(__VA_ARGS__)
#define HUSK_ERROR(...) log_error(__VA_ARGS__)

/* The limit reported to applications. */
static constexpr size_t MAX_WORK_GROUP = 1024;

/* Defaults to one thread per core. HUSK_CPU_THREADS sets a lower number.
   With 1, kernels run on the calling thread, which simplifies debugging. */
static unsigned thread_count()
{
	const unsigned cores = std::max(std::thread::hardware_concurrency(), 1u);
	const char* env = getenv("HUSK_CPU_THREADS");
	const int wanted = env ? atoi(env) : 0;
	return wanted > 0 ? std::min((unsigned)wanted, cores) : cores;
}

static bool log_enabled()
{
	static const bool enabled = getenv("HUSK_GPU_LOG") != nullptr;
	return enabled;
}

/* The native and ISPC backends differ in how the build compiles kernels.
   At run time they are two devices of this backend. */
static DeviceInfo device_info_of(Api api)
{
	DeviceInfo info;
	info.api = api;
	info.enum_index = 0;
	snprintf(info.name, sizeof(info.name), api == Api::ISPC ? "CPU (ISPC)" : "CPU (Native)");
	snprintf(info.vendor, sizeof(info.vendor), "husk");
	snprintf(info.version, sizeof(info.version), api == Api::ISPC ? "ISPC" : "native code");
	info.type = DeviceType::CPU;
	info.global_mem_bytes = platform::physical_memory();
	info.max_alloc_bytes = info.global_mem_bytes;
	info.max_work_group_size = MAX_WORK_GROUP;
	info.compute_units = thread_count();
	info.unified_memory = true;
	info.share_alignment = 16;   /* the largest alignment of a kernel type */
	return info;
}

/* ---- Scheduler ---- */

namespace native { namespace {

struct Dispatch {
	const Entry* entry;
	const void* const* args;
	size_t global[3];
	size_t local[3];     /* groups at the end of the range may be smaller */
	size_t offset[3];
};

static constexpr size_t STACK_SIZE = 1u << 20;

/* ---- Work groups ----

   A lane is a fiber that runs work items one after another. When an
   item reaches a barrier, its lane waits and another lane runs the
   remaining items. Once every item is waiting, the lanes resume in turn
   until the next barrier or the end. Kernels without barriers need no
   lanes and run a row of items per call. */

class GroupRunner {
public:
	/* Returns false if only some items reached a barrier. */
	bool run(const Dispatch& dispatch, const size_t group[3])
	{
		m_dispatch = &dispatch;
		m_next = 0;
		for (int d = 0; d < 3; ++d) {
			m_group[d] = (uint32_t)group[d];
			const size_t left = dispatch.global[d] - group[d] * dispatch.local[d];
			m_size[d] = (uint32_t)(left < dispatch.local[d] ? left : dispatch.local[d]);
		}
		const uint32_t count = m_size[0] * m_size[1] * m_size[2];

		if (!dispatch.entry->has_barriers) {
			Item item;
			for (m_next = 0; m_next < count; m_next += m_size[0]) {
				set_item(item, m_next);
				dispatch.entry->run(&item, m_size[0], dispatch.args);
			}
			return true;
		}

		size_t waiting = 0;
		while (m_next < count) {
			if (waiting == m_lanes.size())
				m_lanes.push_back(std::make_unique<Lane>(this));
			Lane& lane = *m_lanes[waiting];
			lane.fiber.resume();
			waiting += lane.waiting;
		}

		bool agreed = waiting == 0 || waiting == count;
		while (waiting > 0) {
			/* keep the waiting lanes at the front */
			size_t still = 0;
			for (size_t i = 0; i < waiting; ++i) {
				m_lanes[i]->fiber.resume();
				if (m_lanes[i]->waiting)
					std::swap(m_lanes[still++], m_lanes[i]);
			}
			agreed = agreed && (still == 0 || still == waiting);
			waiting = still;
		}
		return agreed;
	}

private:
	/* A fiber and the work item it is running. */
	struct Lane : Item {
		GroupRunner* group;
		bool waiting = false;
		platform::Fiber fiber;

		explicit Lane(GroupRunner* owner) : Item(), group(owner), fiber(&Lane::run, this, STACK_SIZE) {}

		static void run(void* self)
		{
			Lane& lane = *(Lane*)self;
			for (;;) {
				while (lane.group->take_item(lane))
					lane.group->m_dispatch->entry->run(&lane, 1, lane.group->m_dispatch->args);
				lane.fiber.yield();   /* resumes with the next group */
			}
		}
	};

	static void wait_at_barrier(Item* item)
	{
		Lane* lane = static_cast<Lane*>(item);
		lane->waiting = true;
		lane->fiber.yield();
		lane->waiting = false;
	}

	bool take_item(Item& item)
	{
		if (m_next >= m_size[0] * m_size[1] * m_size[2])
			return false;
		set_item(item, m_next++);
		return true;
	}

	/* Sets the ids of the item at an index in the group. */
	void set_item(Item& item, uint32_t index) const
	{
		const uint32_t local[3] = {
			index % m_size[0], index / m_size[0] % m_size[1], index / (m_size[0] * m_size[1]) };
		for (int d = 0; d < 3; ++d) {
			item.local_id[d] = local[d];
			item.group_id[d] = m_group[d];
			item.local_size[d] = m_size[d];
			item.global_id[d] = (uint32_t)(m_dispatch->offset[d] +
				m_group[d] * m_dispatch->local[d] + local[d]);
		}
		item.barrier = &GroupRunner::wait_at_barrier;
	}

	const Dispatch* m_dispatch = nullptr;
	uint32_t m_group[3] = {};
	uint32_t m_size[3] = {};
	uint32_t m_next = 0;
	std::vector<std::unique_ptr<Lane>> m_lanes;
};

/* Runs the groups of a dispatch on a pool of threads. The calling
   thread takes part. */
class GroupPool {
public:
	explicit GroupPool(unsigned thread_count)
	{
		for (unsigned i = 1; i < thread_count; ++i)
			m_threads.emplace_back([this] { work(); });
	}

	~GroupPool()
	{
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			m_quit = true;
		}
		m_wake.notify_all();
		for (std::thread& thread : m_threads)
			thread.join();
	}

	/* Returns once every group has run. False if some items of a group
	   ended while others waited at a barrier. */
	bool run(const Dispatch& dispatch)
	{
		std::lock_guard<std::mutex> one_at_a_time(m_dispatch_mutex);
		for (int d = 0; d < 3; ++d)
			m_groups[d] = (dispatch.global[d] + dispatch.local[d] - 1) / dispatch.local[d];
		m_next = 0;
		m_agreed = true;

		const bool share = m_groups[0] * m_groups[1] * m_groups[2] > 1;
		if (share) {
			std::lock_guard<std::mutex> lock(m_mutex);
			m_dispatch = &dispatch;
			m_sequence++;
			m_wake.notify_all();
		}
		run_groups(dispatch);
		if (share) {
			std::unique_lock<std::mutex> lock(m_mutex);
			m_dispatch = nullptr;   /* threads that wake later skip it */
			m_done.wait(lock, [&] { return m_busy == 0; });
		}
		return m_agreed;
	}

private:
	std::vector<std::thread> m_threads;
	std::mutex m_dispatch_mutex;   /* held for the whole of a dispatch */

	std::mutex m_mutex;            /* guards the members up to m_quit */
	std::condition_variable m_wake;
	std::condition_variable m_done;
	const Dispatch* m_dispatch = nullptr;
	uint64_t m_sequence = 0;       /* dispatch count; each thread joins a dispatch once */
	unsigned m_busy = 0;
	bool m_quit = false;

	size_t m_groups[3] = {};
	std::atomic<size_t> m_next{0};
	std::atomic<bool> m_agreed{true};

	void run_groups(const Dispatch& dispatch)
	{
		static thread_local GroupRunner runner;
		const size_t count = m_groups[0] * m_groups[1] * m_groups[2];
		for (size_t i; (i = m_next.fetch_add(1)) < count; ) {
			const size_t group[3] = { i % m_groups[0], i / m_groups[0] % m_groups[1],
				i / (m_groups[0] * m_groups[1]) };
			if (!runner.run(dispatch, group))
				m_agreed = false;
		}
	}

	void work()
	{
		uint64_t seen = 0;
		std::unique_lock<std::mutex> lock(m_mutex);
		for (;;) {
			m_wake.wait(lock, [&] { return m_quit || (m_dispatch && m_sequence != seen); });
			if (m_quit)
				return;
			seen = m_sequence;
			const Dispatch& dispatch = *m_dispatch;
			m_busy++;
			lock.unlock();
			run_groups(dispatch);
			lock.lock();
			if (--m_busy == 0)
				m_done.notify_all();
		}
	}
};

} } /* namespace husk::native */

namespace {

/* Maps handles to records. The high half of an id is the generation and
   the low half is the slot, starting from 1. Thread-safe. The address of
   a record is stable until it is removed. */
template<typename Record>
class Slots {
public:
	uint64_t add(Record&& record)
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		uint32_t slot;
		if (!m_free.empty()) {
			slot = m_free.back();
			m_free.pop_back();
		} else {
			slot = (uint32_t)m_slots.size();
			m_slots.emplace_back();
		}
		m_slots[slot].record.reset(new Record(std::move(record)));
		return (uint64_t)m_slots[slot].generation << 32 | (uint64_t)(slot + 1);
	}

	/* Returns null for an invalid id. */
	Record* peek(uint64_t id)
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		const uint32_t slot = (uint32_t)id - 1;
		const bool live = slot < m_slots.size() && m_slots[slot].record &&
			m_slots[slot].generation == (uint32_t)(id >> 32);
		return live ? m_slots[slot].record.get() : nullptr;
	}

	/* Like peek(), but logs an error for an invalid id. */
	Record* find(uint64_t id, const char* what, const char* operation)
	{
		Record* record = peek(id);
		if (!record)
			HUSK_ERROR("%s: invalid %s handle %llu", operation, what, (unsigned long long)id);
		return record;
	}

	/* The id must be valid. */
	void remove(uint64_t id)
	{
		std::lock_guard<std::mutex> lock(m_mutex);
		const uint32_t slot = (uint32_t)id - 1;
		m_slots[slot].record.reset();
		m_slots[slot].generation++;
		m_free.push_back(slot);
	}

private:
	struct Slot {
		std::unique_ptr<Record> record;
		uint32_t generation = 0;
	};
	std::mutex m_mutex;
	std::vector<Slot> m_slots;
	std::vector<uint32_t> m_free;
};

/* Zeroed buffer memory. With validation enabled, an inaccessible page
   follows the buffer and releasing it unmaps the memory, so
   out-of-bounds writes and use after release fault immediately. */
class Storage {
public:
	unsigned char* data = nullptr;   /* null if the allocation failed */
	size_t size = 0;
	bool is_shared = false;

	explicit Storage(size_t bytes) : size(bytes)
	{
		if (validating()) {
			const size_t page = platform::page_size();
			m_mapped = (bytes + page - 1) / page * page + page;
			m_memory = (unsigned char*)platform::map_pages(m_mapped);
			if (!m_memory)
				return;
			platform::protect_pages(m_memory + m_mapped - page, page);
			data = m_memory + (m_mapped - page - bytes) / VECTOR_ALIGN * VECTOR_ALIGN;
			return;
		}
		m_memory = new (std::nothrow) unsigned char[bytes + CACHE_LINE]();
		if (m_memory)
			data = (unsigned char*)
				(((uintptr_t)m_memory + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE);
	}

	/* Uses memory owned by the caller. */
	Storage(void* shared, size_t bytes) : data((unsigned char*)shared), size(bytes), is_shared(true) {}

	~Storage()
	{
		if (m_mapped) {
			if (m_memory)
				platform::unmap_pages(m_memory, m_mapped);
			return;
		}
		delete[] m_memory;
	}

	Storage(const Storage&) = delete;
	Storage& operator=(const Storage&) = delete;

private:
	static constexpr size_t CACHE_LINE = 64;
	static constexpr size_t VECTOR_ALIGN = 16;   /* the largest alignment of a kernel type */
	unsigned char* m_memory = nullptr;
	size_t m_mapped = 0;
};

struct BufferRecord {
	std::unique_ptr<Storage> storage;
};

struct StreamRecord {};
struct EventRecord {};

/* Buffers are resolved at dispatch, which detects released buffers. */
struct StagedArg {
	bool set = false;
	Buffer buffer;
	std::vector<unsigned char> bytes;
};

struct KernelRecord {
	const native::Entry* entry;
	std::string name;
	std::vector<StagedArg> args;
};

class NativeDevice final : public BackendDevice, public native::Context {
public:
	DeviceInfo device_info;

	explicit NativeDevice(const DeviceInfo& info)
		: device_info(info), m_pool(info.compute_units),
		  m_start(std::chrono::steady_clock::now()) {}

	~NativeDevice() override { release_extensions(); }

	const DeviceInfo& info() const override { return device_info; }

	/* ---- native::Context ---- */

	void* native() override { return static_cast<native::Context*>(this); }

	unsigned char* bytes(Buffer mem, size_t offset, size_t size, const char* operation) override
	{
		BufferRecord* record = m_buffers.find(mem.id, "buffer", operation);
		if (!record) return nullptr;
		const Storage& storage = *record->storage;
		if (offset > storage.size || size > storage.size - offset) {
			HUSK_ERROR("%s: range [%zu, +%zu) outside a buffer of %zu bytes",
				operation, offset, size, storage.size);
			return nullptr;
		}
		return storage.data + offset;
	}

	/* ---- Programs ---- */

	void set_program_directory(const char* path) override
	{
		std::string dir = path ? path : "";
		if (!dir.empty() && std::filesystem::path(dir).is_relative())
			dir = platform::module_directory() + "/" + dir;
		m_program_dir = dir;
	}

	bool compile_program(const char* name, const char*) override
	{
		HUSK_ERROR("compile_program '%s': the native backend cannot compile source; build the program with the application", name);
		return false;
	}

	bool load_program_il(const char* name, const void*, size_t) override
	{
		HUSK_ERROR("load_program_il '%s': the native backend has no intermediate language", name);
		return false;
	}

	bool has_program(const char* name) override
	{
		return m_programs.find(name) != m_programs.end();
	}

	/* <name>.<native|ispc>.<so|dylib|dll>, compiled by husk_stage_programs() */
	std::string library_path(const std::string& name) const
	{
		return m_program_dir + "/" + name + "." + language() + platform::LIBRARY_EXTENSION;
	}

	bool load_program_from_directory(const char* name) override
	{
		if (m_program_dir.empty()) {
			HUSK_ERROR("program '%s' is not loaded and no program directory is set", name);
			return false;
		}
		const std::string path = library_path(name);
		const std::string symbol = "husk_" + language() + "_program_" + name;
		void* library = platform::load_library(path.c_str());
		void* program = library ? platform::library_symbol(library, symbol.c_str()) : nullptr;
		if (!program) {
			HUSK_ERROR("no loadable program: %s", path.c_str());
			return false;
		}
		add_program(name, (const NativeProgram*)program);
		HUSK_INFO("loaded program: %s", name);
		return true;
	}

	bool ensure_program(const ProgramDesc& desc) override
	{
		if (!desc.name) {
			HUSK_ERROR("ensure_program: descriptor has no name");
			return false;
		}
		/* programs in the directory load on first use */
		if (has_program(desc.name) ||
		    (!m_program_dir.empty() && std::filesystem::exists(library_path(desc.name))))
			return true;
		const NativeProgram* program = device_info.api == Api::ISPC ? desc.ispc : desc.native;
		if (!program) {
			HUSK_ERROR("ensure_program: no usable representation for '%s'", desc.name);
			return false;
		}
		add_program(desc.name, program);
		return true;
	}

	/* ---- Kernels ---- */

	Kernel get_kernel(const char* program, const char* kernel) override
	{
		const std::string full_name = std::string(program) + "::" + kernel;
		const auto known = m_kernel_ids.find(full_name);
		if (known != m_kernel_ids.end())
			return { known->second };
		if (!has_program(program) && !load_program_from_directory(program))
			return {};

		const native::Entry* entry = m_programs[program]->entries;
		while (entry->name && strcmp(entry->name, kernel) != 0)
			entry++;
		if (!entry->name) {
			HUSK_ERROR("kernel '%s' not found in program '%s'", kernel, program);
			return {};
		}
		m_kernels.push_back(KernelRecord{ entry, full_name, {} });
		const uint64_t id = (uint64_t)m_kernels.size();
		m_kernel_ids[full_name] = id;
		return { id };
	}

	bool set_kernel_arg(Kernel kernel, unsigned arg_index, const void* data,
	                    size_t size, size_t) override
	{
		StagedArg* arg = stage(kernel, arg_index, "set_kernel_arg");
		if (!arg) return false;
		arg->buffer = {};
		arg->bytes.assign((const unsigned char*)data, (const unsigned char*)data + size);
		return true;
	}

	bool set_mem_arg(Kernel kernel, unsigned& arg_index, Buffer mem) override
	{
		if (!m_buffers.find(mem.id, "buffer", "set_mem_arg"))
			return false;
		StagedArg* arg = stage(kernel, arg_index, "set_mem_arg");
		if (!arg) return false;
		arg->buffer = mem;
		arg_index++;
		return true;
	}

	bool run_kernel(Kernel kernel, unsigned work_dim,
	                const size_t* global_work_size,
	                const size_t* local_work_size,
	                const size_t* global_work_offset,
	                Stream stream) override
	{
		KernelRecord* record = resolve_kernel(kernel, "run_kernel");
		if (!record || !resolve_stream(stream, "run_kernel"))
			return false;

		native::Dispatch dispatch = {};
		dispatch.entry = record->entry;
		size_t group_size = 1;
		for (unsigned d = 0; d < 3; ++d) {
			const bool used = d < work_dim;
			dispatch.global[d] = used ? global_work_size[d] : 1;
			dispatch.offset[d] = used && global_work_offset ? global_work_offset[d] : 0;
			/* same defaults as the Metal backend */
			dispatch.local[d] = !used ? 1 : local_work_size ? local_work_size[d]
				: work_dim == 1 ? 256 : d < 2 ? 16 : 1;
			group_size *= dispatch.local[d];
		}
		if (group_size == 0 || group_size > MAX_WORK_GROUP) {
			HUSK_ERROR("run_kernel %s: local size is %zu items; it must be between 1 and %zu",
				record->name.c_str(), group_size, MAX_WORK_GROUP);
			return false;
		}

		/* One pointer per argument, followed by the zone counters.
		   Entries built without counters ignore the last pointer. */
		std::vector<void*> pointers(record->args.size() + 1);
		std::vector<const void*> args;
		pointers.back() = m_zone_counters;
		for (size_t i = 0; i < record->args.size(); ++i) {
			const StagedArg& arg = record->args[i];
			if (!arg.set) {
				HUSK_ERROR("run_kernel %s: argument %zu is not set", record->name.c_str(), i);
				return false;
			}
			if (!arg.buffer) {
				args.push_back(arg.bytes.data());
				continue;
			}
			BufferRecord* buffer = m_buffers.find(arg.buffer.id, "buffer", "run_kernel");
			if (!buffer) return false;
			pointers[i] = buffer->storage->data;
			args.push_back(&pointers[i]);
		}
		args.push_back(&pointers.back());
		dispatch.args = args.data();

		const uint64_t start = now_ns();
		const bool agreed = m_pool.run(dispatch);
		const uint64_t end = now_ns();
		if (!agreed)
			HUSK_ERROR("run_kernel %s: some items of a group finished while others waited at a "
				"barrier; every item must reach every barrier", record->name.c_str());

		if (log_enabled())
			HUSK_INFO("%s: %.1f ms", record->name.c_str(), (double)(end - start) * 1e-6);
		if (m_profiling) {
			std::lock_guard<std::mutex> lock(m_records_mutex);
			m_records.push_back(DispatchRecord{ record->name.c_str(), stream.id, m_sequence++,
				dispatch.offset[0], dispatch.global[0] * dispatch.global[1] * dispatch.global[2],
				0, start, end });
			if (m_records.size() > MAX_RECORDS)
				m_records.pop_front();
		}
		return agreed;
	}

	bool run_kernel_indirect(Kernel kernel, unsigned work_dim,
	                         Buffer args, size_t offset,
	                         const size_t* max_global_work_size,
	                         const size_t* local_work_size,
	                         Stream stream) override
	{
		(void)max_global_work_size;
		uint32_t groups[3];
		if (!local_work_size ||
		    !copy_out(args, groups, sizeof(groups), offset, "run_kernel_indirect"))
			return false;
		size_t global[3];
		for (unsigned d = 0; d < work_dim; ++d) {
			global[d] = groups[d] * local_work_size[d];
			if (global[d] == 0)
				return true;
		}
		return run_kernel(kernel, work_dim, global, local_work_size, nullptr, stream);
	}

	size_t kernel_max_local_size(Kernel kernel) override
	{
		return resolve_kernel(kernel, "kernel_max_local_size") ? MAX_WORK_GROUP : 0;
	}

	/* ---- Profiling ---- */

	bool set_dispatch_profiling(bool enabled) override
	{
		m_profiling = enabled;
		return true;
	}

	int drain_dispatch_records(DispatchRecord* out, int capacity) override
	{
		std::lock_guard<std::mutex> lock(m_records_mutex);
		int count = 0;
		for (; count < capacity && !m_records.empty(); ++count) {
			out[count] = m_records.front();
			m_records.pop_front();
		}
		return count;
	}

	bool drain_profile_counters(unsigned* out, int count) override
	{
#ifdef HUSK_PROFILE
		if (count <= 0) return false;
		const int n = count < PROF_ZONE_COUNT ? count : PROF_ZONE_COUNT;
		memcpy(out, m_zone_counters, (size_t)n * sizeof(unsigned));
		memset(m_zone_counters, 0, sizeof(m_zone_counters));
		return true;
#else
		(void)out; (void)count;
		return false;
#endif
	}

	/* ---- Streams and events ---- */

	Stream create_stream() override { return { m_streams.add(StreamRecord{}) }; }

	void release_stream(Stream stream) override
	{
		if (stream && resolve_stream(stream, "release_stream"))
			m_streams.remove(stream.id);
	}

	Event record_event(Stream stream) override
	{
		if (!resolve_stream(stream, "record_event")) return {};
		return { m_events.add(EventRecord{}) };
	}

	bool wait_event(Stream stream, Event event) override
	{
		return resolve_stream(stream, "wait_event") &&
			m_events.find(event.id, "event", "wait_event");
	}

	bool event_complete(Event event) override
	{
		m_events.find(event.id, "event", "event_complete");
		return true;
	}

	void release_event(Event event) override
	{
		if (event && m_events.find(event.id, "event", "release_event"))
			m_events.remove(event.id);
	}

	void finish_stream(Stream stream) override { resolve_stream(stream, "finish_stream"); }

	/* ---- Buffers ---- */

	Buffer create_buffer(size_t size, MemFlag) override
	{
		BufferRecord record = { std::make_unique<Storage>(size) };
		if (!record.storage->data) {
			HUSK_ERROR("create_buffer: allocation of %zu bytes failed", size);
			return {};
		}
		m_total_allocated += size;
		return { m_buffers.add(std::move(record)) };
	}

	Buffer write_buffer(const void* data, size_t size, MemFlag flags) override
	{
		const Buffer mem = create_buffer(size, flags);
		if (mem)
			update_buffer(mem, data, size, 0);
		return mem;
	}

	Buffer share_buffer(void* data, size_t size, MemFlag) override
	{
		return { m_buffers.add(BufferRecord{ std::make_unique<Storage>(data, size) }) };
	}

	void* host_pointer(Buffer mem) override
	{
		return bytes(mem, 0, 0, "host_pointer");
	}

	void read_buffer(Buffer mem, void* data, size_t size) override
	{
		copy_out(mem, data, size, 0, "read_buffer");
	}

	bool update_buffer(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		unsigned char* to = bytes(mem, offset, size, "update_buffer");
		if (!to) return false;
		memcpy(to, data, size);
		return true;
	}

	bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		return update_buffer(mem, data, size, offset);
	}

	bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                 size_t src_offset, size_t dst_offset) override
	{
		const unsigned char* from = bytes(src, src_offset, size, "copy_buffer");
		unsigned char* to = bytes(dst, dst_offset, size, "copy_buffer");
		if (!from || !to) return false;
		memmove(to, from, size);
		return true;
	}

	bool zero_buffer(Buffer mem, size_t size, size_t offset) override
	{
		unsigned char* to = bytes(mem, offset, size, "zero_buffer");
		if (!to) return false;
		memset(to, 0, size);
		return true;
	}

	void release_buffer(Buffer mem) override
	{
		if (!mem) return;
		const BufferRecord* record = m_buffers.find(mem.id, "buffer", "release_buffer");
		if (!record) return;
		if (!record->storage->is_shared)
			m_total_allocated -= record->storage->size;
		m_buffers.remove(mem.id);
	}

	size_t total_allocated() const override { return m_total_allocated; }

	size_t buffer_size(Buffer mem) override
	{
		const BufferRecord* record = m_buffers.peek(mem.id);
		return record ? record->storage->size : 0;
	}

	void flush() override {}
	void finish() override {}
	void finish_transfers() override {}

private:
	static constexpr size_t MAX_RECORDS = 16384;

	std::string language() const { return device_info.api == Api::ISPC ? "ispc" : "native"; }

	void add_program(const std::string& name, const NativeProgram* program)
	{
		m_programs[name] = program;
		note_translation(name, program->kernel_args);
	}

	KernelRecord* resolve_kernel(Kernel handle, const char* operation)
	{
		if (handle.id >= 1 && handle.id <= m_kernels.size())
			return &m_kernels[handle.id - 1];
		HUSK_ERROR("%s: invalid kernel handle %llu", operation, (unsigned long long)handle.id);
		return nullptr;
	}

	bool resolve_stream(Stream stream, const char* operation)
	{
		return !stream || m_streams.find(stream.id, "stream", operation);
	}

	StagedArg* stage(Kernel kernel, unsigned index, const char* operation)
	{
		KernelRecord* record = resolve_kernel(kernel, operation);
		if (!record) return nullptr;
		if (index >= record->args.size())
			record->args.resize(index + 1);
		record->args[index].set = true;
		return &record->args[index];
	}

	bool copy_out(Buffer mem, void* data, size_t size, size_t offset, const char* operation)
	{
		const unsigned char* from = bytes(mem, offset, size, operation);
		if (!from) return false;
		memcpy(data, from, size);
		return true;
	}

	uint64_t now_ns() const
	{
		return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now() - m_start).count();
	}

	native::GroupPool m_pool;
	std::chrono::steady_clock::time_point m_start;

	std::string m_program_dir;
	std::unordered_map<std::string, const NativeProgram*> m_programs;
	std::deque<KernelRecord> m_kernels;   /* id = index + 1; a deque keeps record addresses stable */
	std::unordered_map<std::string, uint64_t> m_kernel_ids;

	Slots<BufferRecord> m_buffers;
	Slots<StreamRecord> m_streams;
	Slots<EventRecord> m_events;
	std::atomic<size_t> m_total_allocated{0};

	bool m_profiling = false;
	uint64_t m_sequence = 0;
	std::mutex m_records_mutex;
	std::deque<DispatchRecord> m_records;
	unsigned m_zone_counters[PROF_ZONE_COUNT] = {};
};

} /* anonymous namespace */

#ifdef HUSK_HAVE_NATIVE
void native_enumerate(std::vector<DeviceInfo>& infos)
{
	infos.push_back(device_info_of(Api::NATIVE));
}

BackendDevice* native_create_device(int)
{
	return new NativeDevice(device_info_of(Api::NATIVE));
}
#endif

#ifdef HUSK_HAVE_ISPC
void ispc_enumerate(std::vector<DeviceInfo>& infos)
{
	infos.push_back(device_info_of(Api::ISPC));
}

BackendDevice* ispc_create_device(int)
{
	return new NativeDevice(device_info_of(Api::ISPC));
}
#endif

} /* namespace husk */
