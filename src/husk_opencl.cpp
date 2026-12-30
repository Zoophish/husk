/* OpenCL 1.2 backend. */

#include "backend.h"
#include "platform.h"

/* Released buffers are destroyed at the next default-queue finish:
   Apple's runtime mishandles immediate release with work in flight. */
#ifndef HUSK_DEFERRED_BUFFER_RELEASE
#define HUSK_DEFERRED_BUFFER_RELEASE 1
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

namespace husk {

#define HUSK_INFO(...)  log_info(__VA_ARGS__)
#define HUSK_ERROR(...) log_error(__VA_ARGS__)

static const char* cl_error_name(cl_int err)
{
	switch (err) {
		case CL_DEVICE_NOT_FOUND:                return "CL_DEVICE_NOT_FOUND";
		case CL_DEVICE_NOT_AVAILABLE:            return "CL_DEVICE_NOT_AVAILABLE";
		case CL_COMPILER_NOT_AVAILABLE:          return "CL_COMPILER_NOT_AVAILABLE";
		case CL_MEM_OBJECT_ALLOCATION_FAILURE:   return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
		case CL_OUT_OF_RESOURCES:                return "CL_OUT_OF_RESOURCES";
		case CL_OUT_OF_HOST_MEMORY:              return "CL_OUT_OF_HOST_MEMORY";
		case CL_MEM_COPY_OVERLAP:                return "CL_MEM_COPY_OVERLAP";
		case CL_BUILD_PROGRAM_FAILURE:           return "CL_BUILD_PROGRAM_FAILURE";
		case CL_MISALIGNED_SUB_BUFFER_OFFSET:    return "CL_MISALIGNED_SUB_BUFFER_OFFSET";
		case CL_INVALID_VALUE:                   return "CL_INVALID_VALUE";
		case CL_INVALID_DEVICE:                  return "CL_INVALID_DEVICE";
		case CL_INVALID_CONTEXT:                 return "CL_INVALID_CONTEXT";
		case CL_INVALID_QUEUE_PROPERTIES:        return "CL_INVALID_QUEUE_PROPERTIES";
		case CL_INVALID_COMMAND_QUEUE:           return "CL_INVALID_COMMAND_QUEUE";
		case CL_INVALID_HOST_PTR:                return "CL_INVALID_HOST_PTR";
		case CL_INVALID_MEM_OBJECT:              return "CL_INVALID_MEM_OBJECT";
		case CL_INVALID_BINARY:                  return "CL_INVALID_BINARY";
		case CL_INVALID_BUILD_OPTIONS:           return "CL_INVALID_BUILD_OPTIONS";
		case CL_INVALID_PROGRAM:                 return "CL_INVALID_PROGRAM";
		case CL_INVALID_PROGRAM_EXECUTABLE:      return "CL_INVALID_PROGRAM_EXECUTABLE";
		case CL_INVALID_KERNEL_NAME:             return "CL_INVALID_KERNEL_NAME";
		case CL_INVALID_KERNEL_DEFINITION:       return "CL_INVALID_KERNEL_DEFINITION";
		case CL_INVALID_KERNEL:                  return "CL_INVALID_KERNEL";
		case CL_INVALID_ARG_INDEX:               return "CL_INVALID_ARG_INDEX";
		case CL_INVALID_ARG_VALUE:               return "CL_INVALID_ARG_VALUE";
		case CL_INVALID_ARG_SIZE:                return "CL_INVALID_ARG_SIZE";
		case CL_INVALID_KERNEL_ARGS:             return "CL_INVALID_KERNEL_ARGS";
		case CL_INVALID_WORK_DIMENSION:          return "CL_INVALID_WORK_DIMENSION";
		case CL_INVALID_WORK_GROUP_SIZE:         return "CL_INVALID_WORK_GROUP_SIZE";
		case CL_INVALID_WORK_ITEM_SIZE:          return "CL_INVALID_WORK_ITEM_SIZE";
		case CL_INVALID_GLOBAL_OFFSET:           return "CL_INVALID_GLOBAL_OFFSET";
		case CL_INVALID_EVENT:                   return "CL_INVALID_EVENT";
		case CL_INVALID_OPERATION:               return "CL_INVALID_OPERATION";
		case CL_INVALID_BUFFER_SIZE:             return "CL_INVALID_BUFFER_SIZE";
		case CL_INVALID_GLOBAL_WORK_SIZE:        return "CL_INVALID_GLOBAL_WORK_SIZE";
		default:                                 return "unknown";
	}
}

static void check_error(cl_int error, const char* operation)
{
	if (error != CL_SUCCESS)
		HUSK_ERROR("OpenCL error during %s: %s (%d)", operation, cl_error_name(error), error);
}

/* Waits for completion with a deadline, like wait_stream in the Metal
   backend. A hung queue never completes, and an unbounded wait would
   block the host. After the deadline, the device is marked as failed. */
#define HUSK_STREAM_WAIT_MS 10000

static bool wait_event_bounded(cl_event evt, const char* operation, Fault& fault)
{
	if (fault.raised())
		return false;
	int waited_us = 0;
	while (waited_us < HUSK_STREAM_WAIT_MS * 1000) {
		cl_int status = 0;
		const cl_int err = clGetEventInfo(
			evt, CL_EVENT_COMMAND_EXECUTION_STATUS,
			sizeof(status), &status, nullptr);
		if (err != CL_SUCCESS) {
			check_error(err, operation);
			return false;
		}
		if (status == CL_COMPLETE)
			return true;
		if (status < 0) {
			check_error(status, operation);
			fault.raise(std::string(operation) + ": " + cl_error_name(status));
			return false;
		}
		/* Fine-grained at first, then coarse. */
		const int step = waited_us < 10000 ? 50 : 1000;
		std::this_thread::sleep_for(std::chrono::microseconds(step));
		waited_us += step;
	}
	HUSK_ERROR("%s: device work did not complete within %d ms "
		"(faulted or wedged queue) — abandoning the wait",
		operation, HUSK_STREAM_WAIT_MS);
	fault.raise(std::string(operation) + ": work did not complete");
	return false;
}

/* Bounded clFinish: a marker event stands in for the queue's tail. */
static bool finish_queue_bounded(cl_command_queue queue, const char* operation, Fault& fault)
{
	if (fault.raised())
		return false;
	cl_event evt = nullptr;
	const cl_int err = clEnqueueMarkerWithWaitList(queue, 0, nullptr, &evt);
	if (err != CL_SUCCESS) {
		check_error(err, operation);
		return false;
	}
	clFlush(queue);
	const bool ok = wait_event_bounded(evt, operation, fault);
	clReleaseEvent(evt);
	return ok;
}

/* The runtime reports rich diagnostics (including async failures that
   otherwise end in a bare trap) only through the context callback. */
static void CL_CALLBACK context_notify(
	const char* errinfo, const void*, size_t, void*)
{
	HUSK_ERROR("OpenCL runtime: %s", errinfo);
}

/* ---- File helpers ---- */

static char* read_file(const char* path, size_t* length_out)
{
	FILE* f = fopen(path, "rb");
	if (f == nullptr) {
		HUSK_ERROR("unable to open file: %s", path);
		return nullptr;
	}

	fseek(f, 0, SEEK_END);
	const long length = ftell(f);
	fseek(f, 0, SEEK_SET);

	char* buffer = (char*)malloc((size_t)length);
	if (fread(buffer, 1, (size_t)length, f) < (size_t)length) {
		HUSK_ERROR("fread: read fewer bytes than expected");
		free(buffer);
		fclose(f);
		return nullptr;
	}

	fclose(f);
	if (length_out)
		*length_out = (size_t)length;
	return buffer;
}

/* Sparse buffers are emulated: a cl_mem covers a prefix of the
   reservation, grows geometrically by copy and shrinks once the
   committed tail falls below half of it. */
static constexpr size_t SPARSE_CHUNK_BYTES = 2u << 20;

static cl_mem_flags to_cl_mem_flags(MemFlag flags)
{
	switch (flags) {
		case MemFlag::READ_ONLY:  return CL_MEM_READ_ONLY;
		case MemFlag::WRITE_ONLY: return CL_MEM_WRITE_ONLY;
		case MemFlag::READ_WRITE: return CL_MEM_READ_WRITE;
	}
	return CL_MEM_READ_WRITE;
}

/* ---- Enumeration ---- */

namespace {

struct EnumeratedDevices {
	std::vector<DeviceInfo> infos;
	std::vector<std::pair<cl_platform_id, cl_device_id>> ids;
};

static EnumeratedDevices& enumerated()
{
	static EnumeratedDevices cache = [] {
		EnumeratedDevices found;
		cl_uint num_platforms = 0;
		if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0)
			return found;
		std::vector<cl_platform_id> platforms(num_platforms);
		clGetPlatformIDs(num_platforms, platforms.data(), nullptr);

		for (cl_platform_id platform : platforms) {
			cl_uint num_devices = 0;
			if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &num_devices) != CL_SUCCESS)
				continue;
			std::vector<cl_device_id> devices(num_devices);
			clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, num_devices, devices.data(), nullptr);

			for (cl_device_id device : devices) {
				DeviceInfo info;
				info.api = Api::OPENCL;
				info.enum_index = (int)found.ids.size();

				clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(info.name) - 1, info.name, nullptr);
				clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(info.vendor) - 1, info.vendor, nullptr);
				clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(info.version) - 1, info.version, nullptr);

				cl_device_type type = 0;
				clGetDeviceInfo(device, CL_DEVICE_TYPE, sizeof(type), &type, nullptr);
				info.type = (type & CL_DEVICE_TYPE_GPU) ? DeviceType::GPU :
				            (type & CL_DEVICE_TYPE_CPU) ? DeviceType::CPU : DeviceType::OTHER;

				cl_ulong mem = 0;
				clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
				info.global_mem_bytes = (size_t)mem;

				mem = 0;
				clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(mem), &mem, nullptr);
				info.max_alloc_bytes = (size_t)mem;

				size_t wg_size = 0;
				clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wg_size), &wg_size, nullptr);
				info.max_work_group_size = wg_size;

				cl_uint units = 0;
				clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(units), &units, nullptr);
				info.compute_units = units;

				cl_bool flag = CL_FALSE;
				clGetDeviceInfo(device, CL_DEVICE_COMPILER_AVAILABLE, sizeof(flag), &flag, nullptr);
				info.can_compile_source = flag == CL_TRUE;

				size_t ext_size = 0;
				clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, nullptr, &ext_size);
				if (ext_size > 1) {
					std::vector<char> extensions(ext_size);
					clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, ext_size, extensions.data(), nullptr);
					info.supports_il = strstr(extensions.data(), "cl_khr_il_program") != nullptr;
				}

				flag = CL_FALSE;
				clGetDeviceInfo(device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(flag), &flag, nullptr);
				info.unified_memory = flag == CL_TRUE;
				info.sparse_chunk_bytes = SPARSE_CHUNK_BYTES;

				found.infos.push_back(info);
				found.ids.emplace_back(platform, device);
			}
		}
		return found;
	}();
	return cache;
}

} /* anonymous namespace */

void opencl_enumerate(std::vector<DeviceInfo>& infos)
{
	for (const DeviceInfo& info : enumerated().infos)
		infos.push_back(info);
}

/* ---- Device ---- */

namespace {

/* Commit state of a sparse buffer. */
struct SparseMap {
	size_t reserved;
	std::vector<uint8_t> committed;

	explicit SparseMap(size_t reserved_bytes)
		: reserved(reserved_bytes),
		  committed((reserved_bytes + SPARSE_CHUNK_BYTES - 1) / SPARSE_CHUNK_BYTES, 0) {}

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

	size_t committed_end() const
	{
		size_t n = committed.size();
		while (n > 0 && !committed[n - 1]) n--;
		const size_t end = n * SPARSE_CHUNK_BYTES;
		return end < reserved ? end : reserved;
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

struct DeviceMemRecord {
	cl_mem clmem;
	size_t size;           /* storage bytes */
	uint32_t generation;
	cl_mem_flags flags;
	std::unique_ptr<SparseMap> sparse;  /* null for ordinary buffers */
};

struct StreamRecord {
	cl_command_queue queue;
	uint32_t generation;
};

struct EventRecord {
	cl_event event;
	uint32_t generation;
};

/* A profiled dispatch whose event has not been drained yet. */
struct PendingDispatch {
	cl_event event;
	const char* kernel;
	uint64_t stream;
	uint64_t sequence;
	size_t work_offset;
	size_t work_size;
};

static bool gpu_log_enabled()
{
	static const bool enabled = getenv("HUSK_GPU_LOG") != nullptr;
	return enabled;
}

/* HUSK_GPU_LOG completion callback; owns its event reference. */
struct DispatchLogCtx {
	std::string name;
};

static void CL_CALLBACK log_dispatch_complete(cl_event event, cl_int, void* user)
{
	DispatchLogCtx* ctx = (DispatchLogCtx*)user;
	cl_ulong queued = 0, start = 0, end = 0;
	clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_QUEUED, sizeof(queued), &queued, nullptr);
	clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr);
	clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr);
	log_info("%s: %.1f ms gpu, %.1f ms queued", ctx->name.c_str(),
		(double)(end - start) / 1e6, (double)(start - queued) / 1e6);
	clReleaseEvent(event);
	delete ctx;
}

/* clCreateProgramWithIL is not in OpenCL 1.2 core; reach it through the
   cl_khr_il_program extension entry point. */
typedef cl_program (CL_API_CALL* clCreateProgramWithILKHR_fn)(
	cl_context, const void*, size_t, cl_int*);

class OpenCLDevice final : public BackendDevice {
public:
	DeviceInfo device_info;
	cl_platform_id m_platform = nullptr;
	cl_device_id m_device = nullptr;
	cl_context m_context = nullptr;
	cl_command_queue m_queue = nullptr;           /* kernel dispatch and reads */
	cl_command_queue m_transfer_queue = nullptr;  /* buffer writes and copies */

	std::string m_program_dir;

	std::unordered_map<std::string, cl_program> m_programs;

	/* Kernel handles are stable per program::kernel name and live for
	   the device's lifetime; repeated get_kernel returns the same one.
	   Names deque: dispatch records point into it. */
	std::vector<cl_kernel> m_kernels;                     /* id = index + 1 */
	std::deque<std::string> m_kernel_names;
	std::unordered_map<std::string, uint64_t> m_kernel_ids;

	/* Dispatch profiling. Queues only time work when created with the
	   profiling property, so enabling recreates them. */
	bool m_profiling = false;
	bool m_prof_queues = false;
	uint64_t m_prof_sequence = 0;
	cl_ulong m_prof_base = 0;
	std::deque<PendingDispatch> m_pending;
	bool m_prof_drop_logged = false;
	static constexpr size_t PROF_PENDING_CAP = 16384;

	cl_mem m_zone_counters = nullptr;

	/* Buffer handles are generational: low 32 bits slot index + 1, high
	   32 bits the slot's generation at allocation. Releasing bumps the
	   generation, so a stale handle fails resolution instead of
	   aliasing whatever reused the slot. Stream and event handles use
	   the same scheme. */
	std::vector<DeviceMemRecord> m_mems;
	std::vector<uint32_t> m_free_mem_slots;
	size_t m_total_allocated = 0;

	/* Released cl_mems awaiting a device-idle point (drain_retired). */
	std::vector<cl_mem> m_retired_mems;
	std::mutex m_retired_mutex;

	std::vector<StreamRecord> m_streams;
	std::vector<uint32_t> m_free_stream_slots;
	std::vector<EventRecord> m_events;
	std::vector<uint32_t> m_free_event_slots;

	cl_command_queue make_queue(const char* operation)
	{
		cl_int err;
		cl_command_queue queue = clCreateCommandQueue(m_context, m_device,
			m_prof_queues ? CL_QUEUE_PROFILING_ENABLE : 0, &err);
		check_error(err, operation);
		return err == CL_SUCCESS ? queue : nullptr;
	}

	bool initialize(cl_device_id device)
	{
		m_device = device;
		m_prof_queues = gpu_log_enabled();

		cl_int err;
		m_context = clCreateContext(nullptr, 1, &m_device, context_notify, nullptr, &err);
		check_error(err, "creating context");
		if (err != CL_SUCCESS) return false;

		m_queue = make_queue("creating command queue");
		if (!m_queue) return false;
		m_transfer_queue = make_queue("creating transfer queue");
		if (!m_transfer_queue) return false;

#ifdef HUSK_PROFILE
		const unsigned zeros[PROF_ZONE_COUNT] = {};
		m_zone_counters = clCreateBuffer(m_context, CL_MEM_READ_WRITE,
			sizeof(zeros), nullptr, &err);
		check_error(err, "creating zone counters");
		if (err != CL_SUCCESS) return false;
		err = clEnqueueWriteBuffer(m_queue, m_zone_counters, CL_TRUE,
			0, sizeof(zeros), zeros, 0, nullptr, nullptr);
		check_error(err, "zeroing zone counters");
		if (err != CL_SUCCESS) return false;
#endif
		return true;
	}

	void cleanup()
	{
		if (m_queue)
			finish();
		for (PendingDispatch& pending : m_pending)
			clReleaseEvent(pending.event);
		m_pending.clear();

		for (EventRecord& event : m_events) {
			if (event.event) clReleaseEvent(event.event);
		}
		m_events.clear();
		m_free_event_slots.clear();

		for (StreamRecord& stream : m_streams) {
			if (stream.queue) clReleaseCommandQueue(stream.queue);
		}
		m_streams.clear();
		m_free_stream_slots.clear();

		drain_retired();
		for (DeviceMemRecord& mem : m_mems) {
			if (mem.clmem) clReleaseMemObject(mem.clmem);
		}
		m_mems.clear();
		m_free_mem_slots.clear();
		m_total_allocated = 0;

		for (cl_kernel kernel : m_kernels)
			clReleaseKernel(kernel);
		m_kernels.clear();
		m_kernel_ids.clear();

		for (auto& program : m_programs)
			clReleaseProgram(program.second);
		m_programs.clear();

		if (m_zone_counters) clReleaseMemObject(m_zone_counters);
		m_zone_counters = nullptr;
		if (m_transfer_queue) clReleaseCommandQueue(m_transfer_queue);
		if (m_queue) clReleaseCommandQueue(m_queue);
		if (m_context) clReleaseContext(m_context);
		m_queue = nullptr;
		m_transfer_queue = nullptr;
		m_context = nullptr;
		m_device = nullptr;
	}

	/* ---- Program loading ---- */

	/* Sources arrive fully translated by the build (tools/kernel_tool):
	   compatibility defines prepended, includes resolved, profile
	   parameter injected. */
	cl_program build_source(const std::string& source)
	{
		const char* src = source.c_str();
		const size_t len = source.size();
		const char* options = source_has_fast_math(source) ? "-cl-fast-relaxed-math" : nullptr;
		cl_int err;
		cl_program program = clCreateProgramWithSource(m_context, 1, &src, &len, &err);
		if (err != CL_SUCCESS) {
			check_error(err, "creating program from source");
			return nullptr;
		}

		err = clBuildProgram(program, 1, &m_device, options, nullptr, nullptr);

		/* Always surface the build log: some implementations succeed
		   with warnings that silently drop kernel functions. */
		size_t log_size = 0;
		clGetProgramBuildInfo(program, m_device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
		if (log_size > 1) {
			std::vector<char> log(log_size);
			clGetProgramBuildInfo(program, m_device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
			if (err != CL_SUCCESS)
				HUSK_ERROR("build log:\n%s", log.data());
			else
				HUSK_INFO("build log:\n%s", log.data());
		}

		if (err != CL_SUCCESS) {
			clReleaseProgram(program);
			return nullptr;
		}
		return program;
	}

	cl_program load_program_binary(const std::string& path)
	{
		size_t buff_len = 0;
		char* buffer = read_file(path.c_str(), &buff_len);
		if (!buffer) return nullptr;

		cl_int binary_status, err;
		cl_program program = clCreateProgramWithBinary(
			m_context, 1, &m_device, &buff_len,
			(const unsigned char**)&buffer, &binary_status, &err);
		free(buffer);
		if (err != CL_SUCCESS) return nullptr;

		err = clBuildProgram(program, 1, &m_device, nullptr, nullptr, nullptr);
		if (err != CL_SUCCESS) {
			clReleaseProgram(program);
			return nullptr;
		}
		return program;
	}

	bool cache_program_binary(cl_program program, const std::string& path)
	{
		size_t binary_size;
		cl_int err = clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES,
			sizeof(size_t), &binary_size, nullptr);
		if (err != CL_SUCCESS) return false;

		std::vector<unsigned char> binary(binary_size);
		unsigned char* binary_ptr = binary.data();
		err = clGetProgramInfo(program, CL_PROGRAM_BINARIES,
			sizeof(unsigned char*), &binary_ptr, nullptr);
		if (err != CL_SUCCESS) return false;

		std::ofstream file(path, std::ios::binary);
		if (!file) return false;
		file.write((char*)binary.data(), (long)binary_size);
		return true;
	}

	/* Load <name> from the program directory: cached binary if current,
	   else compile the translated source and refresh the cache. */
	bool load_program_from_directory(const std::string& name)
	{
		if (m_program_dir.empty()) {
			HUSK_ERROR("program '%s' is not compiled and no program directory is set",
				name.c_str());
			return false;
		}

		/* profile and release builds must not share cached binaries */
#ifdef HUSK_PROFILE
		const std::string bin_path = m_program_dir + "/" + name + ".prof.bin";
#else
		const std::string bin_path = m_program_dir + "/" + name + ".bin";
#endif
		const std::string src_path = m_program_dir + "/" + name + ".cl";

		const std::string source = read_file_string(src_path);
		if (source.empty()) {
			HUSK_ERROR("failed to read program source: %s", src_path.c_str());
			return false;
		}
		note_translation(name, source);

		if (file_is_current(bin_path, src_path)) {
			cl_program program = load_program_binary(bin_path);
			if (program) {
				m_programs[name] = program;
				HUSK_INFO("loaded cached binary for: %s", name.c_str());
				return true;
			}
		}

		cl_program program = build_source(source);
		if (!program) return false;

		m_programs[name] = program;
		cache_program_binary(program, bin_path);
		HUSK_INFO("compiled and cached binary for: %s", name.c_str());
		return true;
	}

	/* Replacing a program orphans kernels created from the old one;
	   their handles stay valid until released with the device. */
	void install_program(const std::string& name, cl_program program)
	{
		auto it = m_programs.find(name);
		if (it != m_programs.end())
			clReleaseProgram(it->second);
		m_programs[name] = program;
	}

	cl_program build_il(const void* bytes, size_t size)
	{
		if (!device_info.supports_il) {
			HUSK_ERROR("build_il: device '%s' does not support IL programs",
				device_info.name);
			return nullptr;
		}

		clCreateProgramWithILKHR_fn create_with_il = (clCreateProgramWithILKHR_fn)
			clGetExtensionFunctionAddressForPlatform(m_platform, "clCreateProgramWithILKHR");
		if (!create_with_il) {
			HUSK_ERROR("build_il: clCreateProgramWithILKHR unavailable");
			return nullptr;
		}

		cl_int err;
		cl_program program = create_with_il(m_context, bytes, size, &err);
		if (err != CL_SUCCESS) {
			check_error(err, "creating program from IL");
			return nullptr;
		}

		err = clBuildProgram(program, 1, &m_device, nullptr, nullptr, nullptr);
		if (err != CL_SUCCESS) {
			check_error(err, "building IL program");
			clReleaseProgram(program);
			return nullptr;
		}
		return program;
	}

	/* Make an embedded program available, unless a directory source of
	   the same name overrides it (the lazy directory path loads it). */
	bool ensure_program(const ProgramDesc& desc) override
	{
		if (!desc.name) {
			HUSK_ERROR("ensure_program: descriptor has no name");
			return false;
		}
		if (m_programs.find(desc.name) != m_programs.end())
			return true;
		if (!m_program_dir.empty() &&
		    std::filesystem::exists(m_program_dir + "/" + desc.name + ".cl"))
			return true;

		cl_program program = nullptr;
		if (desc.il && desc.il_size && device_info.supports_il) {
			program = build_il(desc.il, desc.il_size);
		}
		if (!program && desc.opencl) {
			program = build_source(desc.opencl);
			if (program)
				note_translation(desc.name, desc.opencl);
		}
		if (!program) {
			HUSK_ERROR("ensure_program: no usable representation for '%s'", desc.name);
			return false;
		}
		install_program(desc.name, program);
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

		cl_int err;
		cl_kernel kernel = clCreateKernel(program_it->second, kernel_name.c_str(), &err);
		if (err != CL_SUCCESS) {
			HUSK_ERROR("clCreateKernel failed for '%s': %s (%d)",
				full_name.c_str(), cl_error_name(err), err);

			/* Query the build status: some OpenCL implementations report
			   success from clBuildProgram but produce broken binaries. */
			cl_build_status status;
			clGetProgramBuildInfo(program_it->second, m_device,
				CL_PROGRAM_BUILD_STATUS, sizeof(status), &status, nullptr);
			HUSK_ERROR("  program build status: %d (0=success, -1=none, -2=error, -3=in_progress)",
				(int)status);

			size_t log_size = 0;
			clGetProgramBuildInfo(program_it->second, m_device,
				CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
			if (log_size > 1) {
				std::vector<char> log(log_size);
				clGetProgramBuildInfo(program_it->second, m_device,
					CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
				HUSK_ERROR("  build log:\n%s", log.data());
			}
			return {};
		}

		m_kernels.push_back(kernel);
		m_kernel_names.push_back(full_name);
		const uint64_t id = (uint64_t)m_kernels.size();
		m_kernel_ids[full_name] = id;

#ifdef HUSK_PROFILE
		/* the counters are the last argument; bindings persist on the
		   kernel object */
		if (takes_zone_counters(program_name)) {
			cl_uint num_args = 0;
			clGetKernelInfo(kernel, CL_KERNEL_NUM_ARGS,
				sizeof(num_args), &num_args, nullptr);
			if (num_args > 0)
				check_error(clSetKernelArg(kernel, num_args - 1,
					sizeof(cl_mem), &m_zone_counters), "binding zone counters");
		}
#endif
		return { id };
	}

	cl_kernel resolve_kernel(Kernel handle, const char* operation)
	{
		if (handle.id == 0 || handle.id > m_kernels.size()) {
			HUSK_ERROR("%s: invalid kernel handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return m_kernels[handle.id - 1];
	}

	/* ---- Buffers ---- */

	Buffer store_mem(cl_mem clmem, size_t size, cl_mem_flags flags)
	{
		uint32_t slot;
		if (!m_free_mem_slots.empty()) {
			slot = m_free_mem_slots.back();
			m_free_mem_slots.pop_back();
			m_mems[slot].clmem = clmem;
			m_mems[slot].size = size;
		} else {
			m_mems.push_back(DeviceMemRecord{ clmem, size, 0, 0, nullptr });
			slot = (uint32_t)m_mems.size() - 1;
		}
		m_mems[slot].flags = flags;
		m_mems[slot].sparse.reset();
		m_total_allocated += size;
		return { ((uint64_t)m_mems[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	void retire_mem(cl_mem clmem)
	{
#if HUSK_DEFERRED_BUFFER_RELEASE
		std::lock_guard<std::mutex> lock(m_retired_mutex);
		m_retired_mems.push_back(clmem);
#else
		clReleaseMemObject(clmem);
#endif
	}

	DeviceMemRecord* resolve_mem_record(Buffer handle, const char* operation)
	{
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_mems.size() ||
		    !m_mems[slot - 1].clmem || m_mems[slot - 1].generation != generation) {
			HUSK_ERROR("%s: invalid buffer handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_mems[slot - 1];
	}

	cl_mem resolve_mem(Buffer handle, const char* operation)
	{
		DeviceMemRecord* record = resolve_mem_record(handle, operation);
		return record ? record->clmem : nullptr;
	}

	/* ---- Streams & events ---- */

	cl_command_queue resolve_stream(Stream handle, const char* operation)
	{
		if (handle.id == 0)
			return m_queue;
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_streams.size() ||
		    !m_streams[slot - 1].queue || m_streams[slot - 1].generation != generation) {
			HUSK_ERROR("%s: invalid stream handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return m_streams[slot - 1].queue;
	}

	EventRecord* resolve_event_record(Event handle, const char* operation)
	{
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_events.size() ||
		    !m_events[slot - 1].event || m_events[slot - 1].generation != generation) {
			HUSK_ERROR("%s: invalid event handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_events[slot - 1];
	}

	/* ---- BackendDevice ---- */

	~OpenCLDevice() override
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
		cl_program program = build_source(source);
		if (!program) return false;
		note_translation(name, source);
		install_program(name, program);
		return true;
	}

	bool load_program_il(const char* name, const void* bytes, size_t size) override
	{
		cl_program program = build_il(bytes, size);
		if (!program) return false;
		install_program(name, program);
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

	/* The driver owns the argument ABI; align is unused. */
	bool set_kernel_arg(Kernel kernel, unsigned arg_index, const void* data,
	                    size_t size, size_t) override
	{
		cl_kernel clk = resolve_kernel(kernel, "set_kernel_arg");
		if (!clk) return false;
		cl_int err = clSetKernelArg(clk, arg_index, size, data);
		if (err != CL_SUCCESS) {
			HUSK_ERROR("set_kernel_arg: arg %u failed: %s (%d)", arg_index, cl_error_name(err), err);
			return false;
		}
		return true;
	}

	bool set_mem_arg(Kernel kernel, unsigned& arg_index, Buffer mem) override
	{
		cl_kernel clk = resolve_kernel(kernel, "set_mem_arg");
		if (!clk) return false;
		cl_mem clmem = resolve_mem(mem, "set_mem_arg");
		if (!clmem) return false;
		cl_int err = clSetKernelArg(clk, arg_index, sizeof(cl_mem), &clmem);
		if (err != CL_SUCCESS) {
			HUSK_ERROR("set_mem_arg: arg %u failed: %s (%d)", arg_index, cl_error_name(err), err);
			return false;
		}
		arg_index++;
		return true;
	}

	size_t kernel_max_local_size(Kernel kernel) override
	{
		cl_kernel clk = resolve_kernel(kernel, "kernel_max_local_size");
		if (!clk) return 0;
		size_t size = 0;
		clGetKernelWorkGroupInfo(clk, m_device, CL_KERNEL_WORK_GROUP_SIZE,
		                         sizeof(size), &size, nullptr);
		return size;
	}

	bool run_kernel(Kernel kernel, unsigned work_dim,
	                const size_t* global_work_size,
	                const size_t* local_work_size,
	                const size_t* global_work_offset,
	                Stream stream) override
	{
		cl_kernel clk = resolve_kernel(kernel, "run_kernel");
		if (!clk) return false;
		cl_command_queue queue = resolve_stream(stream, "run_kernel");
		if (!queue) return false;
		cl_event event = nullptr;
		const bool want_event = m_profiling || gpu_log_enabled();
		cl_int err = clEnqueueNDRangeKernel(
			queue, clk, work_dim, global_work_offset,
			global_work_size, local_work_size, 0, nullptr,
			want_event ? &event : nullptr);
		if (err != CL_SUCCESS) {
			check_error(err, "run_kernel");
			return false;
		}
		if (event)
			note_dispatch(event, kernel, stream,
				work_dim, global_work_size, global_work_offset);
		return true;
	}

	void note_dispatch(cl_event event, Kernel kernel, Stream stream,
	                   unsigned work_dim,
	                   const size_t* global_work_size,
	                   const size_t* global_work_offset)
	{
		const char* name = m_kernel_names[kernel.id - 1].c_str();
		if (gpu_log_enabled()) {
			clRetainEvent(event);
			clSetEventCallback(event, CL_COMPLETE,
				log_dispatch_complete, new DispatchLogCtx{ name });
		}
		if (!m_profiling) {
			clReleaseEvent(event);
			return;
		}
		if (m_pending.size() >= PROF_PENDING_CAP) {
			if (!m_prof_drop_logged) {
				HUSK_ERROR("dispatch profiling: pending cap reached, "
					"dropping oldest records (drain more often)");
				m_prof_drop_logged = true;
			}
			clReleaseEvent(m_pending.front().event);
			m_pending.pop_front();
		}
		size_t work_size = 1;
		for (unsigned d = 0; d < work_dim; ++d)
			work_size *= global_work_size[d];
		m_pending.push_back(PendingDispatch{
			event, name, stream.id, m_prof_sequence++,
			global_work_offset ? global_work_offset[0] : 0, work_size });
	}

	bool set_dispatch_profiling(bool enabled) override
	{
		if (enabled && !m_prof_queues) {
			/* The profiling property is fixed at queue creation:
			   drain everything and swap the queues in place — stream
			   handles stay valid. */
			finish();
			m_prof_queues = true;
			clReleaseCommandQueue(m_queue);
			m_queue = make_queue("set_dispatch_profiling");
			for (StreamRecord& stream : m_streams) {
				if (!stream.queue) continue;
				clReleaseCommandQueue(stream.queue);
				stream.queue = make_queue("set_dispatch_profiling");
			}
		}
		m_profiling = enabled;
		return true;
	}

	int drain_dispatch_records(DispatchRecord* out, int capacity) override
	{
		int count = 0;
		for (size_t i = 0; i < m_pending.size() && count < capacity; ) {
			PendingDispatch& pending = m_pending[i];
			cl_int status = CL_COMPLETE;
			clGetEventInfo(pending.event, CL_EVENT_COMMAND_EXECUTION_STATUS,
				sizeof(status), &status, nullptr);
			if (status > CL_COMPLETE) {
				++i;
				continue;
			}
			cl_ulong queued = 0, start = 0, end = 0;
			const bool timed =
				clGetEventProfilingInfo(pending.event, CL_PROFILING_COMMAND_QUEUED,
					sizeof(queued), &queued, nullptr) == CL_SUCCESS &&
				clGetEventProfilingInfo(pending.event, CL_PROFILING_COMMAND_START,
					sizeof(start), &start, nullptr) == CL_SUCCESS &&
				clGetEventProfilingInfo(pending.event, CL_PROFILING_COMMAND_END,
					sizeof(end), &end, nullptr) == CL_SUCCESS;
			if (timed) {
				if (m_prof_base == 0)
					m_prof_base = queued;
				DispatchRecord& record = out[count++];
				record.kernel = pending.kernel;
				record.stream = pending.stream;
				record.sequence = pending.sequence;
				record.work_offset = pending.work_offset;
				record.work_size = pending.work_size;
				record.queue_ns = start - queued;
				record.start_ns = start - m_prof_base;
				record.end_ns = end - m_prof_base;
			}
			clReleaseEvent(pending.event);
			m_pending.erase(m_pending.begin() + (long)i);
		}
		return count;
	}

	bool drain_profile_counters(unsigned* out, int count) override
	{
#ifndef HUSK_PROFILE
		(void)out; (void)count;
		return false;
#else
		if (!m_zone_counters || count <= 0) return false;
		const int n = count < PROF_ZONE_COUNT ? count : PROF_ZONE_COUNT;
		cl_event read_done = nullptr;
		cl_int err = clEnqueueReadBuffer(m_queue, m_zone_counters, CL_FALSE,
			0, (size_t)n * sizeof(unsigned), out, 0, nullptr, &read_done);
		if (err != CL_SUCCESS) {
			check_error(err, "drain_profile_counters");
			return false;
		}
		clFlush(m_queue);
		const bool read_ok = wait_event_bounded(read_done, "drain_profile_counters", *fault());
		clReleaseEvent(read_done);
		if (!read_ok)
			return false;
		const unsigned pattern = 0;
		cl_event fill_done = nullptr;
		err = clEnqueueFillBuffer(m_queue, m_zone_counters, &pattern,
			sizeof(pattern), 0, PROF_ZONE_COUNT * sizeof(unsigned),
			0, nullptr, &fill_done);
		check_error(err, "zeroing zone counters");
		if (err == CL_SUCCESS)
			clReleaseEvent(fill_done);
		return true;
#endif
	}

	Stream create_stream() override
	{
		cl_command_queue queue = make_queue("create_stream");
		if (!queue) return {};
		uint32_t slot;
		if (!m_free_stream_slots.empty()) {
			slot = m_free_stream_slots.back();
			m_free_stream_slots.pop_back();
			m_streams[slot].queue = queue;
		} else {
			m_streams.push_back(StreamRecord{ queue, 0 });
			slot = (uint32_t)m_streams.size() - 1;
		}
		return { ((uint64_t)m_streams[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	void release_stream(Stream stream) override
	{
		if (!stream) return;
		cl_command_queue queue = resolve_stream(stream, "release_stream");
		if (!queue) return;
		/* Release implies flush; queued work completes before deletion. */
		clReleaseCommandQueue(queue);
		const uint32_t slot = (uint32_t)(stream.id & 0xffffffffu) - 1;
		m_streams[slot].queue = nullptr;
		m_streams[slot].generation++;
		m_free_stream_slots.push_back(slot);
	}

	Event record_event(Stream stream) override
	{
		cl_command_queue queue = resolve_stream(stream, "record_event");
		if (!queue) return {};
		cl_event event;
		cl_int err = clEnqueueMarkerWithWaitList(queue, 0, nullptr, &event);
		if (err != CL_SUCCESS) {
			check_error(err, "record_event");
			return {};
		}
		/* Submit the marker now: a cross-queue wait on an event whose
		   queue is never flushed can deadlock. */
		clFlush(queue);
		uint32_t slot;
		if (!m_free_event_slots.empty()) {
			slot = m_free_event_slots.back();
			m_free_event_slots.pop_back();
			m_events[slot].event = event;
		} else {
			m_events.push_back(EventRecord{ event, 0 });
			slot = (uint32_t)m_events.size() - 1;
		}
		return { ((uint64_t)m_events[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	bool wait_event(Stream stream, Event event) override
	{
		cl_command_queue queue = resolve_stream(stream, "wait_event");
		if (!queue) return false;
		EventRecord* record = resolve_event_record(event, "wait_event");
		if (!record) return false;
		cl_int err = clEnqueueBarrierWithWaitList(queue, 1, &record->event, nullptr);
		if (err != CL_SUCCESS) {
			check_error(err, "wait_event");
			return false;
		}
		return true;
	}

	bool event_complete(Event event) override
	{
		EventRecord* record = resolve_event_record(event, "event_complete");
		if (!record) return true;
		cl_int status;
		cl_int err = clGetEventInfo(record->event, CL_EVENT_COMMAND_EXECUTION_STATUS,
			sizeof(status), &status, nullptr);
		if (err != CL_SUCCESS) {
			check_error(err, "event_complete");
			return true;
		}
		if (status < 0)
			HUSK_ERROR("event_complete: event failed with status %d", (int)status);
		return status <= CL_COMPLETE;
	}

	void release_event(Event event) override
	{
		if (!event) return;
		EventRecord* record = resolve_event_record(event, "release_event");
		if (!record) return;
		clReleaseEvent(record->event);
		record->event = nullptr;
		record->generation++;
		m_free_event_slots.push_back((uint32_t)(event.id & 0xffffffffu) - 1);
	}

	void finish_stream(Stream stream) override
	{
		cl_command_queue queue = resolve_stream(stream, "finish_stream");
		if (!queue) return;
		finish_queue_bounded(queue, "finish_stream", *fault());
		if (queue != m_queue)
			return;
		for (const StreamRecord& other : m_streams)
			if (other.queue)
				return;   /* the device may still use released objects */
		finish_transfers();
		drain_retired();
	}

	Buffer create_buffer(size_t size, MemFlag flags) override
	{
		cl_int err;
		cl_mem clmem = clCreateBuffer(m_context, to_cl_mem_flags(flags), size, nullptr, &err);
		if (err != CL_SUCCESS) {
			check_error(err, "create_buffer");
			return {};
		}
		return store_mem(clmem, size, to_cl_mem_flags(flags));
	}

	/* ---- Sparse buffers (emulated) ---- */

	static size_t round_up_chunk(size_t bytes)
	{
		return (bytes + SPARSE_CHUNK_BYTES - 1) / SPARSE_CHUNK_BYTES * SPARSE_CHUNK_BYTES;
	}

	/* Move the record to new_size bytes of storage, keeping the common
	   prefix; the old cl_mem retires at the next idle point. */
	bool resize_storage(DeviceMemRecord& record, size_t new_size)
	{
		cl_int err;
		cl_mem fresh = clCreateBuffer(m_context, record.flags, new_size, nullptr, &err);
		if (err != CL_SUCCESS) {
			check_error(err, "sparse resize");
			return false;
		}
		const size_t keep = record.size < new_size ? record.size : new_size;
		if (keep > 0) {
			err = clEnqueueCopyBuffer(
				m_transfer_queue, record.clmem, fresh, 0, 0, keep, 0, nullptr, nullptr);
			if (err != CL_SUCCESS) {
				check_error(err, "sparse resize");
				clReleaseMemObject(fresh);
				return false;
			}
		}
		retire_mem(record.clmem);
		m_total_allocated = m_total_allocated - record.size + new_size;
		record.clmem = fresh;
		record.size = new_size;
		return true;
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

	Buffer reserve_buffer(size_t size, MemFlag flags) override
	{
		if (size == 0) return {};
		const Buffer handle = create_buffer(SPARSE_CHUNK_BYTES < size ? SPARSE_CHUNK_BYTES : size, flags);
		if (handle)
			m_mems[(uint32_t)(handle.id & 0xffffffffu) - 1].sparse.reset(new SparseMap(size));
		return handle;
	}

	bool commit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		DeviceMemRecord* record = resolve_sparse(mem, offset, size, &first, &end, "commit_buffer");
		if (!record) return false;
		SparseMap& map = *record->sparse;
		size_t needed = end * SPARSE_CHUNK_BYTES;
		if (needed > map.reserved)
			needed = map.reserved;
		if (needed > record->size) {
			size_t grown = round_up_chunk(record->size + record->size / 2);
			if (grown < needed) grown = needed;
			if (grown > map.reserved) grown = map.reserved;
			if (!resize_storage(*record, grown))
				return false;
		}
		for (size_t i = first; i < end; ++i)
			map.committed[i] = 1;
		return true;
	}

	bool decommit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		DeviceMemRecord* record = resolve_sparse(mem, offset, size, &first, &end, "decommit_buffer");
		if (!record) return false;
		SparseMap& map = *record->sparse;
		for (size_t i = first; i < end; ++i)
			map.committed[i] = 0;
		size_t wanted = map.committed_end();
		if (wanted < SPARSE_CHUNK_BYTES) wanted = SPARSE_CHUNK_BYTES;
		if (wanted > map.reserved) wanted = map.reserved;
		if (wanted < record->size / 2)
			return resize_storage(*record, wanted);
		return true;
	}

	size_t committed_bytes(Buffer mem) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "committed_bytes");
		return record && record->sparse ? record->sparse->committed_bytes() : 0;
	}

	Buffer write_buffer(const void* data, size_t size, MemFlag flags) override
	{
		const Buffer handle = create_buffer(size, flags);
		if (!handle) return {};
		cl_event evt = nullptr;
		cl_int err = clEnqueueWriteBuffer(
			m_transfer_queue, resolve_mem(handle, "write_buffer"),
			CL_FALSE, 0, size, data, 0, nullptr, &evt);
		if (err != CL_SUCCESS) {
			check_error(err, "write_buffer");
			release_buffer(handle);
			return {};
		}
		clFlush(m_transfer_queue);
		const bool ok = wait_event_bounded(evt, "write_buffer", *fault());
		clReleaseEvent(evt);
		if (!ok) {
			release_buffer(handle);
			return {};
		}
		return handle;
	}

	void read_buffer(Buffer mem, void* data, size_t size) override
	{
		cl_mem clmem = resolve_mem(mem, "read_buffer");
		if (!clmem) return;
		cl_event evt = nullptr;
		cl_int err = clEnqueueReadBuffer(
			m_queue, clmem, CL_FALSE, 0, size, data, 0, nullptr, &evt);
		if (err != CL_SUCCESS) {
			check_error(err, "read_buffer");
			return;
		}
		clFlush(m_queue);
		wait_event_bounded(evt, "read_buffer", *fault());
		clReleaseEvent(evt);
	}

	bool update_buffer(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		cl_mem clmem = resolve_mem(mem, "update_buffer");
		if (!clmem) return false;
		cl_event evt = nullptr;
		cl_int err = clEnqueueWriteBuffer(
			m_transfer_queue, clmem, CL_FALSE, offset, size, data, 0, nullptr, &evt);
		if (err != CL_SUCCESS) {
			check_error(err, "update_buffer");
			return false;
		}
		clFlush(m_transfer_queue);
		const bool ok = wait_event_bounded(evt, "update_buffer", *fault());
		clReleaseEvent(evt);
		return ok;
	}

	bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		cl_mem clmem = resolve_mem(mem, "update_buffer_async");
		if (!clmem) return false;
		cl_int err = clEnqueueWriteBuffer(
			m_transfer_queue, clmem, CL_FALSE, offset, size, data, 0, nullptr, nullptr);
		if (err != CL_SUCCESS) {
			check_error(err, "update_buffer_async");
			return false;
		}
		return true;
	}

	bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                 size_t src_offset, size_t dst_offset) override
	{
		cl_mem clsrc = resolve_mem(src, "copy_buffer");
		cl_mem cldst = resolve_mem(dst, "copy_buffer");
		if (!clsrc || !cldst) return false;
		cl_int err = clEnqueueCopyBuffer(
			m_transfer_queue, clsrc, cldst, src_offset, dst_offset, size, 0, nullptr, nullptr);
		if (err != CL_SUCCESS) {
			check_error(err, "copy_buffer");
			return false;
		}
		return true;
	}

	bool zero_buffer(Buffer mem, size_t size, size_t offset) override
	{
		cl_mem clmem = resolve_mem(mem, "zero_buffer");
		if (!clmem) return false;
		const cl_uchar pattern = 0;
		/* The event out-param is required: Apple's fill writes garbage
		   that other queues read when it is enqueued without one. */
		cl_event fill_done = nullptr;
		cl_int err = clEnqueueFillBuffer(
			m_transfer_queue, clmem, &pattern, sizeof(pattern),
			offset, size, 0, nullptr, &fill_done);
		if (err != CL_SUCCESS) {
			check_error(err, "zero_buffer");
			return false;
		}
		clReleaseEvent(fill_done);
		return true;
	}

	void release_buffer(Buffer mem) override
	{
		if (!mem) return;
		DeviceMemRecord* record = resolve_mem_record(mem, "release_buffer");
		if (!record) return;
		retire_mem(record->clmem);
		m_total_allocated -= record->size;
		record->clmem = nullptr;
		record->size = 0;
		record->sparse.reset();
		record->generation++;
		m_free_mem_slots.push_back((uint32_t)(mem.id & 0xffffffffu) - 1);
	}

	/* Releases deferred objects once every queue is idle. After a fault
	   the state of the queues is unknown, so the objects are kept. */
	void drain_retired()
	{
		if (fault()->raised())
			return;
		std::lock_guard<std::mutex> lock(m_retired_mutex);
		for (cl_mem mem : m_retired_mems)
			clReleaseMemObject(mem);
		m_retired_mems.clear();
	}

	size_t buffer_size(Buffer mem) override
	{
		const uint32_t slot = (uint32_t)(mem.id & 0xffffffffu);
		const bool live = slot != 0 && slot <= m_mems.size() && m_mems[slot - 1].clmem &&
			m_mems[slot - 1].generation == (uint32_t)(mem.id >> 32);
		if (!live) return 0;
		const DeviceMemRecord& record = m_mems[slot - 1];
		return record.sparse ? record.sparse->reserved : record.size;
	}

	size_t total_allocated() const override
	{
		return m_total_allocated;
	}

	void flush() override
	{
		if (!m_queue) return;
		check_error(clFlush(m_transfer_queue), "flush transfers");
		for (const StreamRecord& stream : m_streams)
			if (stream.queue)
				check_error(clFlush(stream.queue), "flush stream");
		check_error(clFlush(m_queue), "flush");
	}

	void finish() override
	{
		if (!m_queue) return;
		finish_queue_bounded(m_transfer_queue, "finish transfers", *fault());
		for (const StreamRecord& stream : m_streams)
			if (stream.queue)
				finish_queue_bounded(stream.queue, "finish stream", *fault());
		finish_queue_bounded(m_queue, "finish", *fault());
		drain_retired();
	}

	void finish_transfers() override
	{
		if (!m_transfer_queue) return;
		finish_queue_bounded(m_transfer_queue, "finish transfers", *fault());
	}
};

} /* anonymous namespace */

/* ---- Factory ---- */

BackendDevice* opencl_create_device(int index)
{
	EnumeratedDevices& found = enumerated();
	if (index < 0 || index >= (int)found.ids.size()) {
		HUSK_ERROR("opencl_create_device: invalid index %d", index);
		return nullptr;
	}
	OpenCLDevice* device = new OpenCLDevice();
	device->device_info = found.infos[(size_t)index];
	device->m_platform = found.ids[(size_t)index].first;
	if (!device->initialize(found.ids[(size_t)index].second)) {
		delete device;
		return nullptr;
	}
	return device;
}

} /* namespace husk */
