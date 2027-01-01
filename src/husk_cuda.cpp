#include "backend.h"
#include "platform.h"
#include "husk_cuda.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace husk {

#define HUSK_INFO(...)  log_info(__VA_ARGS__)
#define HUSK_ERROR(...) log_error(__VA_ARGS__)

/* ---- Driver API ----

   The subset husk uses, declared here so no CUDA headers are needed.
   Names with a _v2 suffix are the 64-bit entry points. */

namespace {

typedef int CUresult;
typedef int CUdevice;
typedef struct CUmod_st*    CUmodule;
typedef struct CUfunc_st*   CUfunction;
typedef struct CUevent_st*  CUevent;

enum {
	CUDA_SUCCESS = 0,
	CUDA_ERROR_ECC_UNCORRECTABLE = 214,
	CUDA_ERROR_NOT_READY = 600,
	CUDA_ERROR_ILLEGAL_ADDRESS = 700,
	CUDA_ERROR_LAUNCH_TIMEOUT = 702,
	CUDA_ERROR_CONTEXT_IS_DESTROYED = 709,
	CUDA_ERROR_ASSERT = 710,
	CUDA_ERROR_HARDWARE_STACK_ERROR = 714,   /* 700 to 719: faults in a kernel */
	CUDA_ERROR_LAUNCH_FAILED = 719,

	CU_ATTR_MAX_THREADS_PER_BLOCK = 1,
	CU_ATTR_MULTIPROCESSOR_COUNT = 16,
	CU_ATTR_INTEGRATED = 18,
	CU_ATTR_COMPUTE_CAPABILITY_MAJOR = 75,
	CU_ATTR_COMPUTE_CAPABILITY_MINOR = 76,

	CU_FUNC_ATTR_MAX_THREADS_PER_BLOCK = 0,

	CU_JIT_INFO_LOG_BUFFER = 3,
	CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4,
	CU_JIT_ERROR_LOG_BUFFER = 5,
	CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6,

	CU_EVENT_DEFAULT = 0,
	CU_EVENT_DISABLE_TIMING = 2,

	CU_STREAM_NON_BLOCKING = 1,

	CU_MEM_ALLOCATION_TYPE_PINNED = 1,
	CU_MEM_LOCATION_TYPE_DEVICE = 1,
	CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3,
	CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0,
};

typedef unsigned long long CUmemGenericAllocationHandle;

struct CUmemLocation {
	int type;
	int id;
};

struct CUmemAllocationProp {
	int type;
	int requestedHandleTypes;
	CUmemLocation location;
	void* win32HandleMetaData;
	struct {
		unsigned char compressionType;
		unsigned char gpuDirectRDMACapable;
		unsigned short usage;
		unsigned char reserved[4];
	} allocFlags;
};

struct CUmemAccessDesc {
	CUmemLocation location;
	int flags;
};

struct DriverApi {
	CUresult (*cuInit)(unsigned flags);
	CUresult (*cuDriverGetVersion)(int* version);
	CUresult (*cuGetErrorString)(CUresult error, const char** str);

	CUresult (*cuDeviceGetCount)(int* count);
	CUresult (*cuDeviceGet)(CUdevice* device, int ordinal);
	CUresult (*cuDeviceGetName)(char* name, int len, CUdevice device);
	CUresult (*cuDeviceTotalMem)(size_t* bytes, CUdevice device);
	CUresult (*cuDeviceGetAttribute)(int* value, int attribute, CUdevice device);

	CUresult (*cuDevicePrimaryCtxRetain)(CUcontext* ctx, CUdevice device);
	CUresult (*cuDevicePrimaryCtxRelease)(CUdevice device);
	CUresult (*cuCtxSetCurrent)(CUcontext ctx);
	CUresult (*cuCtxSynchronize)(void);

	CUresult (*cuModuleLoadDataEx)(CUmodule* module, const void* image,
	                               unsigned num_options, int* options, void** values);
	CUresult (*cuModuleUnload)(CUmodule module);
	CUresult (*cuModuleGetFunction)(CUfunction* function, CUmodule module, const char* name);
	CUresult (*cuFuncGetAttribute)(int* value, int attribute, CUfunction function);

	CUresult (*cuLaunchKernel)(CUfunction function,
	                           unsigned grid_x, unsigned grid_y, unsigned grid_z,
	                           unsigned block_x, unsigned block_y, unsigned block_z,
	                           unsigned shared_bytes, CUstream stream,
	                           void** params, void** extra);

	CUresult (*cuStreamCreate)(CUstream* stream, unsigned flags);
	CUresult (*cuStreamDestroy)(CUstream stream);
	CUresult (*cuStreamSynchronize)(CUstream stream);
	CUresult (*cuStreamWaitEvent)(CUstream stream, CUevent event, unsigned flags);

	CUresult (*cuEventCreate)(CUevent* event, unsigned flags);
	CUresult (*cuEventRecord)(CUevent event, CUstream stream);
	CUresult (*cuEventQuery)(CUevent event);
	CUresult (*cuEventDestroy)(CUevent event);
	CUresult (*cuEventElapsedTime)(float* ms, CUevent start, CUevent end);

	CUresult (*cuMemAlloc)(CUdeviceptr* ptr, size_t bytes);
	CUresult (*cuMemFree)(CUdeviceptr ptr);
	CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr dst, const void* src, size_t bytes, CUstream stream);
	CUresult (*cuMemcpyDtoHAsync)(void* dst, CUdeviceptr src, size_t bytes, CUstream stream);
	CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream);
	CUresult (*cuMemsetD8Async)(CUdeviceptr ptr, unsigned char value, size_t bytes, CUstream stream);

	/* Stream-ordered free (CUDA 11.2+); optional. */
	CUresult (*cuMemFreeAsync)(CUdeviceptr ptr, CUstream stream);

	/* Virtual memory management (CUDA 10.2+); optional. */
	CUresult (*cuMemGetAllocationGranularity)(size_t* granularity,
	                                          const CUmemAllocationProp* prop, int option);
	CUresult (*cuMemAddressReserve)(CUdeviceptr* ptr, size_t size, size_t alignment,
	                                CUdeviceptr addr, unsigned long long flags);
	CUresult (*cuMemAddressFree)(CUdeviceptr ptr, size_t size);
	CUresult (*cuMemCreate)(CUmemGenericAllocationHandle* handle, size_t size,
	                        const CUmemAllocationProp* prop, unsigned long long flags);
	CUresult (*cuMemRelease)(CUmemGenericAllocationHandle handle);
	CUresult (*cuMemMap)(CUdeviceptr ptr, size_t size, size_t offset,
	                     CUmemGenericAllocationHandle handle, unsigned long long flags);
	CUresult (*cuMemUnmap)(CUdeviceptr ptr, size_t size);
	CUresult (*cuMemSetAccess)(CUdeviceptr ptr, size_t size,
	                           const CUmemAccessDesc* desc, size_t count);

	bool loaded = false;
	bool vmm = false;
};

static void* load_library(const char* const* names, int count)
{
	for (int i = 0; i < count; ++i) {
#ifdef _WIN32
		void* lib = (void*)LoadLibraryA(names[i]);
#else
		void* lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
#endif
		if (lib)
			return lib;
	}
	return nullptr;
}

static void* load_symbol(void* lib, const char* name)
{
#ifdef _WIN32
	return (void*)GetProcAddress((HMODULE)lib, name);
#else
	return dlsym(lib, name);
#endif
}

static DriverApi load_driver()
{
	DriverApi api = {};
#ifdef _WIN32
	static const char* names[] = { "nvcuda.dll" };
#else
	static const char* names[] = { "libcuda.so.1", "libcuda.so" };
#endif
	void* lib = load_library(names, sizeof(names) / sizeof(names[0]));
	if (!lib)
		return api;

	bool ok = true;
	auto load = [&](auto& fn, const char* name) {
		*(void**)&fn = load_symbol(lib, name);
		ok = ok && fn != nullptr;
	};
	load(api.cuInit, "cuInit");
	load(api.cuDriverGetVersion, "cuDriverGetVersion");
	load(api.cuGetErrorString, "cuGetErrorString");
	load(api.cuDeviceGetCount, "cuDeviceGetCount");
	load(api.cuDeviceGet, "cuDeviceGet");
	load(api.cuDeviceGetName, "cuDeviceGetName");
	load(api.cuDeviceTotalMem, "cuDeviceTotalMem_v2");
	load(api.cuDeviceGetAttribute, "cuDeviceGetAttribute");
	load(api.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
	load(api.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
	load(api.cuCtxSetCurrent, "cuCtxSetCurrent");
	load(api.cuCtxSynchronize, "cuCtxSynchronize");
	load(api.cuModuleLoadDataEx, "cuModuleLoadDataEx");
	load(api.cuModuleUnload, "cuModuleUnload");
	load(api.cuModuleGetFunction, "cuModuleGetFunction");
	load(api.cuFuncGetAttribute, "cuFuncGetAttribute");
	load(api.cuLaunchKernel, "cuLaunchKernel");
	load(api.cuStreamCreate, "cuStreamCreate");
	load(api.cuStreamDestroy, "cuStreamDestroy_v2");
	load(api.cuStreamSynchronize, "cuStreamSynchronize");
	load(api.cuStreamWaitEvent, "cuStreamWaitEvent");
	load(api.cuEventCreate, "cuEventCreate");
	load(api.cuEventRecord, "cuEventRecord");
	load(api.cuEventQuery, "cuEventQuery");
	load(api.cuEventDestroy, "cuEventDestroy_v2");
	load(api.cuEventElapsedTime, "cuEventElapsedTime");
	load(api.cuMemAlloc, "cuMemAlloc_v2");
	load(api.cuMemFree, "cuMemFree_v2");
	load(api.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
	load(api.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
	load(api.cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2");
	load(api.cuMemsetD8Async, "cuMemsetD8Async");

	if (!ok) {
		HUSK_ERROR("CUDA driver found but missing entry points; ignoring it");
		return DriverApi{};
	}
	api.loaded = true;
	*(void**)&api.cuMemFreeAsync = load_symbol(lib, "cuMemFreeAsync");

	bool vmm = true;
	auto load_vmm = [&](auto& fn, const char* name) {
		*(void**)&fn = load_symbol(lib, name);
		vmm = vmm && fn != nullptr;
	};
	load_vmm(api.cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity");
	load_vmm(api.cuMemAddressReserve, "cuMemAddressReserve");
	load_vmm(api.cuMemAddressFree, "cuMemAddressFree");
	load_vmm(api.cuMemCreate, "cuMemCreate");
	load_vmm(api.cuMemRelease, "cuMemRelease");
	load_vmm(api.cuMemMap, "cuMemMap");
	load_vmm(api.cuMemUnmap, "cuMemUnmap");
	load_vmm(api.cuMemSetAccess, "cuMemSetAccess");
	api.vmm = vmm;
	return api;
}

static DriverApi& driver();

/* Allocation properties of device-local sparse chunks. */
static CUmemAllocationProp sparse_prop(CUdevice device)
{
	CUmemAllocationProp prop = {};
	prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	prop.location.id = device;
	return prop;
}

/* Commit granularity; 0 without virtual memory management. */
static size_t sparse_chunk_bytes(CUdevice device)
{
	if (!driver().vmm)
		return 0;
	size_t granularity = 0;
	const CUmemAllocationProp prop = sparse_prop(device);
	if (driver().cuMemGetAllocationGranularity(&granularity, &prop,
	        CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || granularity == 0)
		return 0;
	const size_t floor = 2u << 20;
	return granularity >= floor ? granularity
		: (floor + granularity - 1) / granularity * granularity;
}

static DriverApi& driver()
{
	static DriverApi api = load_driver();
	return api;
}

static const char* cu_error(CUresult result)
{
	const char* str = nullptr;
	if (driver().cuGetErrorString)
		driver().cuGetErrorString(result, &str);
	return str ? str : "unknown CUDA error";
}

static bool cu_check(CUresult result, const char* operation)
{
	if (result == CUDA_SUCCESS)
		return true;
	HUSK_ERROR("%s: %s", operation, cu_error(result));
	return false;
}

/* Errors that make the context unusable. */
static bool is_fatal(CUresult result)
{
	return result == CUDA_ERROR_ECC_UNCORRECTABLE ||
	       result == CUDA_ERROR_ILLEGAL_ADDRESS ||
	       result == CUDA_ERROR_LAUNCH_TIMEOUT ||
	       result == CUDA_ERROR_CONTEXT_IS_DESTROYED ||
	       result == CUDA_ERROR_ASSERT ||
	       (result >= CUDA_ERROR_HARDWARE_STACK_ERROR && result <= CUDA_ERROR_LAUNCH_FAILED);
}

static bool driver_ready()
{
	static const bool ready = [] {
		return driver().loaded && driver().cuInit(0) == CUDA_SUCCESS;
	}();
	return ready;
}

/* ---- NVRTC (HUSK_CUDA_NVRTC) ---- */

#ifdef HUSK_CUDA_NVRTC

typedef int nvrtcResult;
typedef struct _nvrtcProgram* nvrtcProgram;
enum { NVRTC_SUCCESS = 0 };

struct NvrtcApi {
	const char* (*nvrtcGetErrorString)(nvrtcResult result);
	nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram* program, const char* source,
	                                  const char* name, int num_headers,
	                                  const char* const* headers,
	                                  const char* const* include_names);
	nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram program, int num_options,
	                                   const char** options);
	nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram program, size_t* size);
	nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram program, char* log);
	nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram program, size_t* size);
	nvrtcResult (*nvrtcGetPTX)(nvrtcProgram program, char* ptx);
	nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram* program);

	bool loaded = false;
};

static NvrtcApi load_nvrtc()
{
	NvrtcApi api = {};
	static const char* names[] = {
#ifdef HUSK_CUDA_NVRTC_LIB
		HUSK_CUDA_NVRTC_LIB,
#endif
#ifdef _WIN32
		"nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc64_111_0.dll",
#else
		"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2",
#endif
	};
	void* lib = load_library(names, sizeof(names) / sizeof(names[0]));
	if (!lib)
		return api;

	bool ok = true;
	auto load = [&](auto& fn, const char* name) {
		*(void**)&fn = load_symbol(lib, name);
		ok = ok && fn != nullptr;
	};
	load(api.nvrtcGetErrorString, "nvrtcGetErrorString");
	load(api.nvrtcCreateProgram, "nvrtcCreateProgram");
	load(api.nvrtcCompileProgram, "nvrtcCompileProgram");
	load(api.nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
	load(api.nvrtcGetProgramLog, "nvrtcGetProgramLog");
	load(api.nvrtcGetPTXSize, "nvrtcGetPTXSize");
	load(api.nvrtcGetPTX, "nvrtcGetPTX");
	load(api.nvrtcDestroyProgram, "nvrtcDestroyProgram");

	if (!ok) {
		HUSK_ERROR("NVRTC found but missing entry points; ignoring it");
		return NvrtcApi{};
	}
	api.loaded = true;
	return api;
}

static NvrtcApi& nvrtc()
{
	static NvrtcApi api = load_nvrtc();
	return api;
}

static bool nvrtc_ready()
{
	return nvrtc().loaded;
}

/* CUDA C++ -> PTX, with options and named headers beyond the
   backend's own. Returns an empty string on failure. */
static std::string nvrtc_compile(const char* name, const char* source,
                                 int cc_major, int cc_minor,
                                 const char* const* extra_options = nullptr,
                                 int extra_count = 0,
                                 const char* const* headers = nullptr,
                                 const char* const* header_names = nullptr,
                                 int header_count = 0)
{
	const CompileTimer timer("program", name);
	NvrtcApi& rtc = nvrtc();
	nvrtcProgram program = nullptr;
	nvrtcResult result = rtc.nvrtcCreateProgram(&program, source, name,
		header_count, headers, header_names);
	if (result != NVRTC_SUCCESS) {
		HUSK_ERROR("nvrtcCreateProgram '%s': %s", name, rtc.nvrtcGetErrorString(result));
		return "";
	}

	char arch[64];
#ifdef HUSK_CUDA_ARCH
	(void)cc_major; (void)cc_minor;
	snprintf(arch, sizeof(arch), "--gpu-architecture=compute_%s", HUSK_CUDA_ARCH);
#else
	snprintf(arch, sizeof(arch), "--gpu-architecture=compute_%d%d", cc_major, cc_minor);
#endif
	/* default-device mirrors OpenCL: functions and file-scope tables
	   are device code without annotation */
	std::vector<const char*> options = { arch, "--device-as-default-execution-space" };
	if (source_has_fast_math(source))
		options.push_back("--use_fast_math");
	for (int i = 0; i < extra_count; ++i)
		options.push_back(extra_options[i]);
	result = rtc.nvrtcCompileProgram(program, (int)options.size(), options.data());

	size_t log_size = 0;
	rtc.nvrtcGetProgramLogSize(program, &log_size);
	if (log_size > 1) {
		std::string log(log_size, '\0');
		rtc.nvrtcGetProgramLog(program, &log[0]);
		if (result != NVRTC_SUCCESS)
			HUSK_ERROR("kernel compile failed for '%s':\n%s", name, log.c_str());
		else
			HUSK_INFO("kernel compile log for '%s':\n%s", name, log.c_str());
	} else if (result != NVRTC_SUCCESS) {
		HUSK_ERROR("kernel compile failed for '%s': %s",
			name, rtc.nvrtcGetErrorString(result));
	}

	std::string ptx;
	if (result == NVRTC_SUCCESS) {
		size_t ptx_size = 0;
		rtc.nvrtcGetPTXSize(program, &ptx_size);
		ptx.resize(ptx_size);
		rtc.nvrtcGetPTX(program, &ptx[0]);
	}
	rtc.nvrtcDestroyProgram(&program);
	return ptx;
}

#else

static bool nvrtc_ready() { return false; }

#endif /* HUSK_CUDA_NVRTC */

} /* anonymous namespace */

#ifdef HUSK_CUDA_NVRTC
std::string cuda::compile_translation(const char* name, const char* source,
                                      const char* const* options, int option_count)
{
	if (nvrtc_ready())
		return nvrtc_compile(name, source, 7, 5, options, option_count);
	HUSK_ERROR("cannot compile '%s': NVRTC not found; set HUSK_CUDA_NVRTC_LIB", name);
	return "";
}
#endif

/* ---- Enumeration ---- */

void cuda_enumerate(std::vector<DeviceInfo>& infos)
{
	if (!driver_ready())
		return;
	DriverApi& cu = driver();

	int driver_version = 0;
	cu.cuDriverGetVersion(&driver_version);

	int count = 0;
	if (cu.cuDeviceGetCount(&count) != CUDA_SUCCESS)
		return;
	for (int i = 0; i < count; ++i) {
		CUdevice device = 0;
		if (cu.cuDeviceGet(&device, i) != CUDA_SUCCESS)
			continue;

		DeviceInfo info;
		info.api = Api::CUDA;
		info.enum_index = i;
		cu.cuDeviceGetName(info.name, sizeof(info.name), device);
		snprintf(info.vendor, sizeof(info.vendor), "NVIDIA");

		int cc_major = 0, cc_minor = 0, max_threads = 0, mp_count = 0, integrated = 0;
		cu.cuDeviceGetAttribute(&cc_major, CU_ATTR_COMPUTE_CAPABILITY_MAJOR, device);
		cu.cuDeviceGetAttribute(&cc_minor, CU_ATTR_COMPUTE_CAPABILITY_MINOR, device);
		cu.cuDeviceGetAttribute(&max_threads, CU_ATTR_MAX_THREADS_PER_BLOCK, device);
		cu.cuDeviceGetAttribute(&mp_count, CU_ATTR_MULTIPROCESSOR_COUNT, device);
		cu.cuDeviceGetAttribute(&integrated, CU_ATTR_INTEGRATED, device);
		snprintf(info.version, sizeof(info.version), "CUDA %d.%d sm_%d%d",
			driver_version / 1000, (driver_version % 1000) / 10, cc_major, cc_minor);

		info.type = DeviceType::GPU;
		cu.cuDeviceTotalMem(&info.global_mem_bytes, device);
		info.max_alloc_bytes = info.global_mem_bytes;  /* no per-allocation cap */
		info.max_work_group_size = (size_t)max_threads;
		info.compute_units = (unsigned)mp_count;
		info.can_compile_source = nvrtc_ready();
		info.supports_il = true;
		info.unified_memory = integrated != 0;
		info.sparse_chunk_bytes = sparse_chunk_bytes(device);

		infos.push_back(info);
	}
}

/* ---- Device ---- */

namespace {

/* Commit state of a sparse buffer and, per chunk, the physical
   allocation mapped behind it. */
struct SparseChunks {
	size_t chunk;
	size_t reserved;
	std::vector<uint8_t> committed;
	std::vector<CUmemGenericAllocationHandle> handles;

	SparseChunks(size_t chunk_bytes, size_t reserved_bytes)
		: chunk(chunk_bytes), reserved(reserved_bytes),
		  committed((reserved_bytes + chunk_bytes - 1) / chunk_bytes, 0),
		  handles(committed.size(), 0) {}

	size_t bytes(size_t i) const
	{
		const size_t start = i * chunk;
		return reserved - start < chunk ? reserved - start : chunk;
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
		*first = offset / chunk;
		*end = (offset + size + chunk - 1) / chunk;
		return true;
	}
};

struct DeviceMemRecord {
	CUdeviceptr ptr;
	size_t size;
	uint32_t generation;
	std::unique_ptr<SparseChunks> sparse;  /* null for ordinary buffers */

	/* Bytes counted in total_allocated. */
	size_t held() const { return sparse ? sparse->committed_bytes() : size; }
};

/* cuLaunchKernel takes one pointer per argument, so set_* calls stage
   the value bytes — buffer args stage the resolved device pointer —
   and run_kernel builds the pointer array. */
struct StagedArg {
	unsigned index;
	std::vector<unsigned char> bytes;
	size_t align;  /* host type alignment; 0 = from size */
};

struct KernelRecord {
	CUfunction function;  /* null for the launcher's entries */
	int max_threads;  /* per block, from the JIT'd function */
	std::vector<StagedArg> args;
	std::string name;
	bool zone_counters;  /* the entry takes the counter buffer */
	bool external;  /* dispatched by the launcher */
};

struct StreamRecord {
	CUstream stream = nullptr;
	uint32_t generation = 0;
	bool alive = false;
};

struct EventRecord {
	CUevent event = nullptr;
	uint32_t generation = 0;
	bool alive = false;
};

struct PendingDispatch {
	CUevent start;
	CUevent end;
	const char* kernel;
	uint64_t stream;
	uint64_t sequence;
	size_t work_offset;
	size_t work_size;
};

/* handle ids hold a generation in the high half, a 1-based slot in the low */
static uint64_t make_handle(uint32_t slot, uint32_t generation)
{
	return ((uint64_t)generation << 32) | (uint64_t)(slot + 1);
}

static uint32_t handle_slot(uint64_t id) { return (uint32_t)id - 1; }
static uint32_t handle_generation(uint64_t id) { return (uint32_t)(id >> 32); }

class CudaDevice final : public BackendDevice, public cuda::Context {
public:
	DeviceInfo device_info;
	CUdevice m_device = 0;
	CUcontext m_ctx = nullptr;
	int m_cc_major = 0;
	int m_cc_minor = 0;
	/* husk's null stream is an ordinary in-order lane, so it is an
	   owned non-blocking stream — the legacy CUDA default stream
	   would synchronise against every other stream in the process. */
	CUstream m_default_stream = nullptr;
	CUstream m_transfer_stream = nullptr;

	std::string m_program_dir;

	std::unordered_map<std::string, CUmodule> m_modules;
	std::unordered_map<std::string, std::string> m_sources;   /* translations */
	cuda::Launcher* m_launcher = nullptr;
	CUdeviceptr m_zone_counters = 0;

	std::vector<KernelRecord> m_kernels;                  /* id = index + 1 */
	std::deque<std::string> m_kernel_names;               /* records point into it */
	std::unordered_map<std::string, uint64_t> m_kernel_ids;

	bool m_profiling = false;
	CUevent m_prof_base = nullptr;
	uint64_t m_prof_sequence = 0;
	std::deque<PendingDispatch> m_pending;
	bool m_prof_drop_logged = false;
	static constexpr size_t PROF_PENDING_CAP = 16384;

	std::vector<DeviceMemRecord> m_mems;
	std::vector<uint32_t> m_free_mem_slots;
	size_t m_total_allocated = 0;

	std::vector<StreamRecord> m_streams;
	std::vector<uint32_t> m_free_stream_slots;
	std::vector<EventRecord> m_events;
	std::vector<uint32_t> m_free_event_slots;

	/* The current context is per thread and devices are driven from
	   several, so every entry point re-asserts it (a TLS store). */
	void current()
	{
		driver().cuCtxSetCurrent(m_ctx);
	}

	/* Like husk::cu_check, but marks the device as failed on a fatal
	   error. */
	bool cu_check(CUresult result, const char* operation)
	{
		if (is_fatal(result))
			fault()->raise(std::string(operation) + ": " + cu_error(result));
		return husk::cu_check(result, operation);
	}

	bool initialize(int ordinal)
	{
		DriverApi& cu = driver();
		if (!cu_check(cu.cuDeviceGet(&m_device, ordinal), "cuda device"))
			return false;
		if (!cu_check(cu.cuDevicePrimaryCtxRetain(&m_ctx, m_device), "cuda context"))
			return false;
		cu.cuDeviceGetAttribute(&m_cc_major, CU_ATTR_COMPUTE_CAPABILITY_MAJOR, m_device);
		cu.cuDeviceGetAttribute(&m_cc_minor, CU_ATTR_COMPUTE_CAPABILITY_MINOR, m_device);
		current();
		if (!cu_check(cu.cuStreamCreate(&m_default_stream, CU_STREAM_NON_BLOCKING), "cuda stream") ||
		    !cu_check(cu.cuStreamCreate(&m_transfer_stream, CU_STREAM_NON_BLOCKING), "cuda stream"))
			return false;
#ifdef HUSK_PROFILE
		if (!cu_check(cu.cuMemAlloc(&m_zone_counters, PROF_ZONE_COUNT * sizeof(unsigned)),
		              "zone counter buffer"))
			return false;
		cu.cuMemsetD8Async(m_zone_counters, 0, PROF_ZONE_COUNT * sizeof(unsigned),
			m_transfer_stream);
		cu.cuStreamSynchronize(m_transfer_stream);
#endif
		return true;
	}

	~CudaDevice() override
	{
		DriverApi& cu = driver();
		if (!m_ctx)
			return;
		current();
		cu.cuCtxSynchronize();
		release_extensions();
		for (PendingDispatch& pending : m_pending) {
			cu.cuEventDestroy(pending.start);
			cu.cuEventDestroy(pending.end);
		}
		if (m_prof_base)
			cu.cuEventDestroy(m_prof_base);
		for (EventRecord& record : m_events)
			if (record.alive)
				cu.cuEventDestroy(record.event);
		for (StreamRecord& record : m_streams)
			if (record.alive)
				cu.cuStreamDestroy(record.stream);
		for (DeviceMemRecord& record : m_mems) {
			if (!record.ptr)
				continue;
			if (record.sparse) {
				for (size_t i = 0; i < record.sparse->committed.size(); ++i)
					if (record.sparse->committed[i])
						unmap_chunk(record, i);
				cu.cuMemAddressFree(record.ptr, record.size);
			} else {
				cu.cuMemFree(record.ptr);
			}
		}
		if (m_zone_counters)
			cu.cuMemFree(m_zone_counters);
		for (auto& entry : m_modules)
			cu.cuModuleUnload(entry.second);
		if (m_default_stream)
			cu.cuStreamDestroy(m_default_stream);
		if (m_transfer_stream)
			cu.cuStreamDestroy(m_transfer_stream);
		cu.cuDevicePrimaryCtxRelease(m_device);
	}

	const DeviceInfo& info() const override
	{
		return device_info;
	}

	void* native() override
	{
		return static_cast<cuda::Context*>(this);
	}

	/* ---- Program loading ---- */

	bool build_il(const std::string& name, const void* bytes, size_t size)
	{
		/* PTX must reach the driver null-terminated */
		std::string image((const char*)bytes, size);

		char error_log[4096] = {};
		char info_log[4096] = {};
		int options[] = {
			CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
			CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
		};
		void* values[] = {
			error_log, (void*)(size_t)sizeof(error_log),
			info_log, (void*)(size_t)sizeof(info_log),
		};

		CUmodule module = nullptr;
		const CUresult result = driver().cuModuleLoadDataEx(&module, image.c_str(),
			4, options, values);
		if (result != CUDA_SUCCESS) {
			HUSK_ERROR("ptx load failed for '%s': %s\n%s",
				name.c_str(), cu_error(result), error_log);
			return false;
		}
		if (info_log[0])
			HUSK_INFO("ptx load log for '%s':\n%s", name.c_str(), info_log);
		m_modules[name] = module;
		if (m_launcher)
			m_launcher->forget(name.c_str());
		return true;
	}

	void remember_source(const std::string& name, const std::string& source)
	{
		m_sources[name] = source;
		note_translation(name, source);
	}

	bool launcher_claims(const char* program, const char* kernel)
	{
		auto it = m_sources.find(program);
		return m_launcher && it != m_sources.end() &&
		       m_launcher->claims(program, kernel, it->second);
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
#ifdef HUSK_CUDA_NVRTC
		if (nvrtc_ready()) {
			const std::string ptx = nvrtc_compile(name, source, m_cc_major, m_cc_minor);
			if (ptx.empty())
				return false;
			current();
			if (!build_il(name, ptx.data(), ptx.size()))
				return false;
			remember_source(name, source);
			return true;
		}
#endif
		(void)source;
		HUSK_ERROR("compile_program '%s': no NVRTC; precompile to PTX", name);
		return false;
	}

	bool load_program_il(const char* name, const void* bytes, size_t size) override
	{
		current();
		return build_il(name, bytes, size);
	}

	bool has_program(const char* name) override
	{
		return m_modules.find(name) != m_modules.end();
	}

	/* <name>.cu is a self-contained translation written by the build
	   (tools/kernel_tool --text); .ptx is an offline compile of one. */
	bool directory_has_program(const char* name)
	{
		if (m_program_dir.empty())
			return false;
		const std::string stem = m_program_dir + "/" + std::string(name);
		return (nvrtc_ready() && std::filesystem::exists(stem + ".cu")) ||
		       std::filesystem::exists(stem + ".ptx");
	}

	bool load_program_from_directory(const char* name) override
	{
		if (m_program_dir.empty()) {
			HUSK_ERROR("program '%s' is not loaded and no program directory is set", name);
			return false;
		}
		const std::string stem = m_program_dir + "/" + std::string(name);

		if (file_is_current(stem + ".ptx", stem + ".cu")) {
			const std::string image = read_file_string(stem + ".ptx");
			current();
			if (!image.empty() && build_il(name, image.data(), image.size())) {
				remember_source(name, read_file_string(stem + ".cu"));
				HUSK_INFO("loaded program: %s", name);
				return true;
			}
		}
#ifdef HUSK_CUDA_NVRTC
		if (nvrtc_ready()) {
			const std::string source = read_file_string(stem + ".cu");
			if (!source.empty()) {
				const std::string ptx =
					nvrtc_compile(name, source.c_str(), m_cc_major, m_cc_minor);
				if (ptx.empty())
					return false;
				current();
				if (!build_il(name, ptx.data(), ptx.size()))
					return false;
				remember_source(name, source);
				std::ofstream(stem + ".ptx", std::ios::binary)
					.write(ptx.data(), (std::streamsize)ptx.size());
				HUSK_INFO("compiled and cached program: %s", name);
				return true;
			}
		}
#endif
		HUSK_ERROR("no loadable program: %s", stem.c_str());
		return false;
	}

	bool ensure_program(const ProgramDesc& desc) override
	{
		if (!desc.name) {
			HUSK_ERROR("ensure_program: descriptor has no name");
			return false;
		}
		if (m_modules.find(desc.name) != m_modules.end())
			return true;
		/* a directory override defers to the lazy path */
		if (directory_has_program(desc.name))
			return true;
		if (desc.il && desc.il_size) {
			current();
			return build_il(desc.name, desc.il, desc.il_size);
		}
#ifdef HUSK_CUDA_NVRTC
		if (desc.cuda && nvrtc_ready())
			return compile_program(desc.name, desc.cuda);
#endif
		HUSK_ERROR("ensure_program: no usable representation for '%s'", desc.name);
		return false;
	}

	/* ---- Kernels ---- */

	Kernel get_kernel(const char* program, const char* kernel) override
	{
		const std::string full_name = std::string(program) + "::" + kernel;

		auto it = m_kernel_ids.find(full_name);
		if (it != m_kernel_ids.end())
			return { it->second };

		auto module_it = m_modules.find(program);
		if (module_it == m_modules.end()) {
			if (!load_program_from_directory(program))
				return {};
			module_it = m_modules.find(program);
		}

		current();
		CUfunction function = nullptr;
		int max_threads = 0;
		const CUresult result =
			driver().cuModuleGetFunction(&function, module_it->second, kernel);
		const bool external = result != CUDA_SUCCESS && launcher_claims(program, kernel);
		if (external) {
			max_threads = (int)device_info.max_work_group_size;
		} else if (result != CUDA_SUCCESS) {
			HUSK_ERROR("kernel '%s' not found in program '%s': %s",
				kernel, program, cu_error(result));
			return {};
		} else {
			driver().cuFuncGetAttribute(&max_threads,
				CU_FUNC_ATTR_MAX_THREADS_PER_BLOCK, function);
		}

		m_kernels.push_back(KernelRecord{ function, max_threads, {}, full_name,
			takes_zone_counters(program), external });
		m_kernel_names.push_back(full_name);
		const uint64_t id = (uint64_t)m_kernels.size();
		m_kernel_ids[full_name] = id;
		return { id };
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

	void stage_arg(KernelRecord& kernel, unsigned index, const void* data, size_t size,
	               size_t align)
	{
		auto it = kernel.args.begin();
		while (it != kernel.args.end() && it->index < index)
			++it;
		if (it == kernel.args.end() || it->index != index)
			it = kernel.args.insert(it, StagedArg{index, {}, 0});
		it->bytes.assign((const unsigned char*)data, (const unsigned char*)data + size);
		it->align = align;
	}

	bool set_kernel_arg(Kernel kernel, unsigned arg_index, const void* data,
	                    size_t size, size_t align) override
	{
		KernelRecord* record = resolve_kernel(kernel, "set_kernel_arg");
		if (!record) return false;
		stage_arg(*record, arg_index, data, size, align);
		return true;
	}

	bool set_mem_arg(Kernel kernel, unsigned& arg_index, Buffer mem) override
	{
		KernelRecord* record = resolve_kernel(kernel, "set_mem_arg");
		if (!record) return false;
		DeviceMemRecord* mem_record = resolve_mem_record(mem, "set_mem_arg");
		if (!mem_record) return false;
		stage_arg(*record, arg_index, &mem_record->ptr, sizeof(CUdeviceptr),
			alignof(CUdeviceptr));
		arg_index++;
		return true;
	}

	/* ---- Handle tables ---- */

	Buffer store_mem(CUdeviceptr ptr, size_t size, SparseChunks* sparse = nullptr)
	{
		uint32_t slot;
		if (!m_free_mem_slots.empty()) {
			slot = m_free_mem_slots.back();
			m_free_mem_slots.pop_back();
			m_mems[slot].ptr = ptr;
			m_mems[slot].size = size;
		} else {
			m_mems.push_back(DeviceMemRecord{ ptr, size, 0, nullptr });
			slot = (uint32_t)m_mems.size() - 1;
		}
		m_mems[slot].sparse.reset(sparse);
		m_total_allocated += m_mems[slot].held();
		return { make_handle(slot, m_mems[slot].generation) };
	}

	DeviceMemRecord* resolve_mem_record(Buffer handle, const char* operation)
	{
		const uint32_t slot = handle_slot(handle.id);
		if (slot >= m_mems.size() || !m_mems[slot].ptr ||
		    m_mems[slot].generation != handle_generation(handle.id)) {
			HUSK_ERROR("%s: invalid buffer handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_mems[slot];
	}

	bool resolve_cu_stream(Stream handle, const char* operation, CUstream* stream)
	{
		if (handle.id == 0) {
			*stream = m_default_stream;
			return true;
		}
		const uint32_t slot = handle_slot(handle.id);
		if (slot >= m_streams.size() || !m_streams[slot].alive ||
		    m_streams[slot].generation != handle_generation(handle.id)) {
			HUSK_ERROR("%s: invalid stream handle %llu",
				operation, (unsigned long long)handle.id);
			*stream = nullptr;
			return false;
		}
		*stream = m_streams[slot].stream;
		return true;
	}

	EventRecord* resolve_event_record(Event handle, const char* operation)
	{
		const uint32_t slot = handle_slot(handle.id);
		if (slot >= m_events.size() || !m_events[slot].alive ||
		    m_events[slot].generation != handle_generation(handle.id)) {
			HUSK_ERROR("%s: invalid event handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_events[slot];
	}

	/* ---- Dispatch ---- */

	/* Largest power of two <= cap dividing size, so the exact global
	   size launches when the block choice is left to us. */
	static size_t pick_block(size_t size, size_t cap)
	{
		size_t block = 1;
		while (block * 2 <= cap && size % (block * 2) == 0)
			block *= 2;
		return block;
	}

	size_t kernel_max_local_size(Kernel kernel) override
	{
		KernelRecord* record = resolve_kernel(kernel, "kernel_max_local_size");
		if (!record) return 0;
		return (size_t)record->max_threads;
	}

	bool run_kernel(Kernel kernel, unsigned work_dim,
	                const size_t* global_work_size,
	                const size_t* local_work_size,
	                const size_t* global_work_offset,
	                Stream stream) override
	{
		KernelRecord* record = resolve_kernel(kernel, "run_kernel");
		if (!record) return false;
		CUstream s;
		if (!resolve_cu_stream(stream, "run_kernel", &s))
			return false;
		current();

		uint32_t offset[4] = {};
		for (unsigned d = 0; global_work_offset && d < work_dim; ++d)
			offset[d] = (uint32_t)global_work_offset[d];

		/* One pointer per argument in argument order; the zone counter
		   pointer and global work offset trail, matching the kernel tool's
		   entry rewrite. The driver reads only as many entries as the
		   entry declares, so the extras are inert where absent. The
		   launcher's entries take the same sequence packed as a struct. */
		std::vector<void*> params;
		std::vector<unsigned char> packed;
		if (record->external) {
			if (!pack_params(*record, offset, packed))
				return false;
		} else {
			params.reserve(record->args.size() + 2);
			for (StagedArg& arg : record->args) {
				if (arg.index != (unsigned)params.size()) {
					HUSK_ERROR("run_kernel %s: argument %u is not set",
						record->name.c_str(), (unsigned)params.size());
					return false;
				}
				params.push_back(arg.bytes.data());
			}
			if (record->zone_counters)
				params.push_back(&m_zone_counters);
			params.push_back(offset);
		}

		size_t global[3] = { 1, 1, 1 };
		size_t block[3] = { 1, 1, 1 };
		for (unsigned d = 0; d < work_dim && d < 3; ++d)
			global[d] = global_work_size[d];
		if (local_work_size) {
			for (unsigned d = 0; d < work_dim && d < 3; ++d) {
				block[d] = local_work_size[d];
				if (block[d] == 0 || global[d] % block[d] != 0) {
					HUSK_ERROR("run_kernel %s: global size %zu is not a "
						"multiple of local size %zu",
						record->name.c_str(), global[d], block[d]);
					return false;
				}
			}
		} else {
			const size_t max_threads =
				record->max_threads > 0 ? (size_t)record->max_threads : 256;
			if (work_dim == 1) {
				block[0] = pick_block(global[0], max_threads < 256 ? max_threads : 256);
			} else {
				block[0] = pick_block(global[0], 16);
				block[1] = pick_block(global[1], 16);
			}
		}

		CUevent prof_start = nullptr, prof_end = nullptr;
		if (m_profiling) {
			driver().cuEventCreate(&prof_start, CU_EVENT_DEFAULT);
			driver().cuEventCreate(&prof_end, CU_EVENT_DEFAULT);
			if (prof_start)
				driver().cuEventRecord(prof_start, s);
		}

		bool launched;
		if (record->external) {
			launched = launch_external(*record, packed, work_dim, global, stream);
		} else {
			const CUresult result = driver().cuLaunchKernel(record->function,
				(unsigned)(global[0] / block[0]),
				(unsigned)(global[1] / block[1]),
				(unsigned)(global[2] / block[2]),
				(unsigned)block[0], (unsigned)block[1], (unsigned)block[2],
				0, s, params.data(), nullptr);
			launched = cu_check(result, ("run_kernel " + record->name).c_str());
		}
		if (!launched) {
			if (prof_start) driver().cuEventDestroy(prof_start);
			if (prof_end) driver().cuEventDestroy(prof_end);
			return false;
		}

		if (m_profiling && prof_start && prof_end) {
			driver().cuEventRecord(prof_end, s);
			note_dispatch(prof_start, prof_end, kernel, stream,
				work_dim, global_work_size, global_work_offset);
		}
		return true;
	}

	/* ---- The launcher's entries ---- */

	/* Staged arguments laid out as the entry's parameter struct:
	   natural alignment, the zone counter pointer and the global work
	   offset trailing, matching the kernel tool's entry rewrite. */
	bool pack_params(KernelRecord& record, const uint32_t* offset,
	                 std::vector<unsigned char>& out)
	{
		size_t struct_align = 4;
		const auto append = [&](const void* data, size_t size, size_t align) {
			out.resize((out.size() + align - 1) / align * align, 0);
			out.insert(out.end(), (const unsigned char*)data, (const unsigned char*)data + size);
			if (align > struct_align)
				struct_align = align;
		};
		unsigned expected = 0;
		for (StagedArg& arg : record.args) {
			if (arg.index != expected++) {
				HUSK_ERROR("run_kernel %s: argument %u is not set",
					record.name.c_str(), expected - 1);
				return false;
			}
			size_t align = arg.align;
			if (align == 0) {
				align = 1;
				while (align * 2 <= arg.bytes.size() && align < 16)
					align *= 2;
			}
			append(arg.bytes.data(), arg.bytes.size(), align);
		}
		if (record.zone_counters)
			append(&m_zone_counters, sizeof(CUdeviceptr), alignof(CUdeviceptr));
		append(offset, 4 * sizeof(uint32_t), alignof(uint32_t));
		out.resize((out.size() + struct_align - 1) / struct_align * struct_align, 0);
		return true;
	}

	bool launch_external(KernelRecord& record, const std::vector<unsigned char>& packed,
	                     unsigned work_dim, const size_t* global, Stream stream)
	{
		if (!m_launcher) {
			HUSK_ERROR("run_kernel %s: the extension that dispatches it is not loaded",
				record.name.c_str());
			return false;
		}
		const size_t split = record.name.find("::");
		const std::string program = record.name.substr(0, split);
		const std::string kernel = record.name.substr(split + 2);
		cuda::Launch launch;
		launch.program = program.c_str();
		launch.kernel = kernel.c_str();
		launch.source = &m_sources[program];
		launch.params = packed.data();
		launch.params_size = packed.size();
		launch.work_dim = work_dim;
		launch.global_size = global;
		launch.stream = stream;
		return m_launcher->launch(launch);
	}

	/* ---- cuda::Context ---- */

	CUcontext context() override
	{
		return m_ctx;
	}

	void make_current() override
	{
		current();
	}

	CUstream stream(Stream handle) override
	{
		CUstream s = nullptr;
		resolve_cu_stream(handle, "cuda::Context::stream", &s);
		return s;
	}

	CUdeviceptr pointer(Buffer handle) override
	{
		DeviceMemRecord* record = resolve_mem_record(handle, "cuda::Context::pointer");
		return record ? record->ptr : 0;
	}

	CUdeviceptr alloc(size_t bytes) override
	{
		current();
		CUdeviceptr ptr = 0;
		if (!cu_check(driver().cuMemAlloc(&ptr, bytes), "cuda::Context::alloc"))
			return 0;
		return ptr;
	}

	bool upload(CUdeviceptr dst, const void* data, size_t bytes, Stream stream) override
	{
		CUstream s;
		if (!resolve_cu_stream(stream, "cuda::Context::upload", &s))
			return false;
		current();
		return cu_check(driver().cuMemcpyHtoDAsync(dst, data, bytes, s), "cuda::Context::upload");
	}

	bool download(void* data, CUdeviceptr src, size_t bytes, Stream stream) override
	{
		CUstream s;
		if (!resolve_cu_stream(stream, "cuda::Context::download", &s))
			return false;
		current();
		return cu_check(driver().cuMemcpyDtoHAsync(data, src, bytes, s), "cuda::Context::download");
	}

	void retire(Stream stream, CUdeviceptr ptr) override
	{
		if (!ptr) return;
		CUstream s;
		if (!resolve_cu_stream(stream, "cuda::Context::retire", &s))
			return;
		current();
		DriverApi& cu = driver();
		if (!stream) {
			/* the null stream waits for every other stream's work */
			for (StreamRecord& record : m_streams) {
				if (!record.alive)
					continue;
				CUevent event = nullptr;
				if (cu.cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
					continue;
				cu.cuEventRecord(event, record.stream);
				cu.cuStreamWaitEvent(s, event, 0);
				cu.cuEventDestroy(event);
			}
		}
		if (cu.cuMemFreeAsync) {
			cu_check(cu.cuMemFreeAsync(ptr, s), "cuda::Context::retire");
		} else {
			cu.cuStreamSynchronize(s);
			cu.cuMemFree(ptr);
		}
	}

	bool finish(Stream stream) override
	{
		CUstream s;
		if (!resolve_cu_stream(stream, "cuda::Context::finish", &s))
			return false;
		current();
		return cu_check(driver().cuStreamSynchronize(s), "cuda::Context::finish");
	}

	std::string compile(const char* name, const char* source,
	                    const char* const* options, int option_count,
	                    const char* const* headers, const char* const* header_names,
	                    int header_count) override
	{
#ifdef HUSK_CUDA_NVRTC
		if (nvrtc_ready())
			return nvrtc_compile(name, source, m_cc_major, m_cc_minor,
				options, option_count, headers, header_names, header_count);
#else
		(void)source; (void)options; (void)option_count;
		(void)headers; (void)header_names; (void)header_count;
#endif
		HUSK_ERROR("cuda::Context::compile '%s': no NVRTC", name);
		return "";
	}

	std::string prebuilt(const char* program, const char* extension) override
	{
		if (m_program_dir.empty())
			return "";
		const std::string stem = m_program_dir + "/" + program;
		const std::string binary = stem + "." + extension;
		/* the program may have been compiled from another source since */
		if (!file_is_current(binary, stem + ".cu") || read_file_string(stem + ".cu") != m_sources[program])
			return "";
		return read_file_string(binary);
	}

	void set_launcher(cuda::Launcher* launcher) override
	{
		m_launcher = launcher;
	}

	/* ---- Dispatch profiling ---- */

	void note_dispatch(CUevent start, CUevent end, Kernel kernel, Stream stream,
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
			driver().cuEventDestroy(m_pending.front().start);
			driver().cuEventDestroy(m_pending.front().end);
			m_pending.pop_front();
		}
		size_t work_size = 1;
		for (unsigned d = 0; d < work_dim; ++d)
			work_size *= global_work_size[d];
		m_pending.push_back(PendingDispatch{
			start, end, m_kernel_names[kernel.id - 1].c_str(), stream.id,
			m_prof_sequence++,
			global_work_offset ? global_work_offset[0] : 0, work_size });
	}

	bool set_dispatch_profiling(bool enabled) override
	{
		current();
		if (enabled && !m_prof_base) {
			driver().cuEventCreate(&m_prof_base, CU_EVENT_DEFAULT);
			if (m_prof_base)
				driver().cuEventRecord(m_prof_base, m_default_stream);
		}
		m_profiling = enabled && m_prof_base;
		return m_profiling == enabled;
	}

	int drain_dispatch_records(DispatchRecord* out, int capacity) override
	{
		current();
		int count = 0;
		for (size_t i = 0; i < m_pending.size() && count < capacity; ) {
			PendingDispatch& pending = m_pending[i];
			if (driver().cuEventQuery(pending.end) != CUDA_SUCCESS) {
				++i;
				continue;
			}
			float start_ms = 0.0f, end_ms = 0.0f;
			if (driver().cuEventElapsedTime(&start_ms, m_prof_base, pending.start)
			        == CUDA_SUCCESS &&
			    driver().cuEventElapsedTime(&end_ms, m_prof_base, pending.end)
			        == CUDA_SUCCESS) {
				DispatchRecord& record = out[count++];
				record.kernel = pending.kernel;
				record.stream = pending.stream;
				record.sequence = pending.sequence;
				record.work_offset = pending.work_offset;
				record.work_size = pending.work_size;
				record.queue_ns = 0;  /* enqueue time is not observable */
				record.start_ns = (uint64_t)(start_ms * 1e6);
				record.end_ns = (uint64_t)(end_ms * 1e6);
			}
			driver().cuEventDestroy(pending.start);
			driver().cuEventDestroy(pending.end);
			m_pending.erase(m_pending.begin() + (long)i);
		}
		return count;
	}

	bool drain_profile_counters(unsigned* out, int count) override
	{
		if (!m_zone_counters || count <= 0)
			return false;
		current();
		const size_t n = (size_t)(count < PROF_ZONE_COUNT ? count : PROF_ZONE_COUNT);
		driver().cuMemcpyDtoHAsync(out, m_zone_counters,
			n * sizeof(unsigned), m_transfer_stream);
		driver().cuMemsetD8Async(m_zone_counters, 0,
			PROF_ZONE_COUNT * sizeof(unsigned), m_transfer_stream);
		return cu_check(driver().cuStreamSynchronize(m_transfer_stream),
			"drain_profile_counters");
	}

	/* ---- Streams and events ---- */

	Stream create_stream() override
	{
		current();
		CUstream stream = nullptr;
		if (!cu_check(driver().cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
		              "create_stream"))
			return {};
		uint32_t slot;
		if (!m_free_stream_slots.empty()) {
			slot = m_free_stream_slots.back();
			m_free_stream_slots.pop_back();
		} else {
			m_streams.push_back(StreamRecord{});
			slot = (uint32_t)m_streams.size() - 1;
		}
		m_streams[slot].stream = stream;
		m_streams[slot].alive = true;
		return { make_handle(slot, m_streams[slot].generation) };
	}

	void release_stream(Stream stream) override
	{
		if (!stream) return;
		CUstream s;
		if (!resolve_cu_stream(stream, "release_stream", &s))
			return;
		current();
		driver().cuStreamSynchronize(s);
		driver().cuStreamDestroy(s);
		StreamRecord& record = m_streams[handle_slot(stream.id)];
		record.stream = nullptr;
		record.alive = false;
		record.generation++;
		m_free_stream_slots.push_back(handle_slot(stream.id));
	}

	Event record_event(Stream stream) override
	{
		CUstream s;
		if (!resolve_cu_stream(stream, "record_event", &s))
			return {};
		current();
		CUevent event = nullptr;
		if (!cu_check(driver().cuEventCreate(&event, CU_EVENT_DISABLE_TIMING),
		              "record_event") ||
		    !cu_check(driver().cuEventRecord(event, s), "record_event")) {
			if (event)
				driver().cuEventDestroy(event);
			return {};
		}
		uint32_t slot;
		if (!m_free_event_slots.empty()) {
			slot = m_free_event_slots.back();
			m_free_event_slots.pop_back();
		} else {
			m_events.push_back(EventRecord{});
			slot = (uint32_t)m_events.size() - 1;
		}
		m_events[slot].event = event;
		m_events[slot].alive = true;
		return { make_handle(slot, m_events[slot].generation) };
	}

	bool wait_event(Stream stream, Event event) override
	{
		CUstream s;
		if (!resolve_cu_stream(stream, "wait_event", &s))
			return false;
		EventRecord* record = resolve_event_record(event, "wait_event");
		if (!record) return false;
		current();
		return cu_check(driver().cuStreamWaitEvent(s, record->event, 0), "wait_event");
	}

	bool event_complete(Event event) override
	{
		EventRecord* record = resolve_event_record(event, "event_complete");
		if (!record) return true;
		current();
		const CUresult result = driver().cuEventQuery(record->event);
		if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_READY)
			cu_check(result, "event_complete");
		return result != CUDA_ERROR_NOT_READY;
	}

	void release_event(Event event) override
	{
		if (!event) return;
		EventRecord* record = resolve_event_record(event, "release_event");
		if (!record) return;
		current();
		driver().cuEventDestroy(record->event);
		record->event = nullptr;
		record->alive = false;
		record->generation++;
		m_free_event_slots.push_back(handle_slot(event.id));
	}

	void finish_stream(Stream stream) override
	{
		CUstream s;
		if (!resolve_cu_stream(stream, "finish_stream", &s))
			return;
		current();
		cu_check(driver().cuStreamSynchronize(s), "finish_stream");
	}

	/* ---- Buffers ---- */

	Buffer create_buffer(size_t size, MemFlag flags) override
	{
		(void)flags;
		current();
		CUdeviceptr ptr = 0;
		if (!cu_check(driver().cuMemAlloc(&ptr, size), "create_buffer"))
			return {};
		return store_mem(ptr, size);
	}

	Buffer write_buffer(const void* data, size_t size, MemFlag flags) override
	{
		const Buffer handle = create_buffer(size, flags);
		if (!handle) return {};
		update_buffer(handle, data, size, 0);
		return handle;
	}

	/* Blocking reads order against the null stream only, matching the
	   header contract; other streams need an event or finish first. */
	void read_buffer(Buffer mem, void* data, size_t size) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "read_buffer");
		if (!record) return;
		current();
		driver().cuMemcpyDtoHAsync(data, record->ptr, size, m_default_stream);
		cu_check(driver().cuStreamSynchronize(m_default_stream), "read_buffer");
	}

	bool update_buffer(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		if (!update_buffer_async(mem, data, size, offset))
			return false;
		return cu_check(driver().cuStreamSynchronize(m_transfer_stream), "update_buffer");
	}

	bool update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "update_buffer");
		if (!record) return false;
		current();
		return cu_check(driver().cuMemcpyHtoDAsync(record->ptr + offset, data, size,
			m_transfer_stream), "update_buffer");
	}

	bool copy_buffer(Buffer src, Buffer dst, size_t size,
	                 size_t src_offset, size_t dst_offset) override
	{
		DeviceMemRecord* src_record = resolve_mem_record(src, "copy_buffer");
		DeviceMemRecord* dst_record = resolve_mem_record(dst, "copy_buffer");
		if (!src_record || !dst_record) return false;
		current();
		return cu_check(driver().cuMemcpyDtoDAsync(dst_record->ptr + dst_offset,
			src_record->ptr + src_offset, size, m_transfer_stream), "copy_buffer");
	}

	bool zero_buffer(Buffer mem, size_t size, size_t offset) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "zero_buffer");
		if (!record) return false;
		current();
		return cu_check(driver().cuMemsetD8Async(record->ptr + offset, 0, size,
			m_transfer_stream), "zero_buffer");
	}

	void release_buffer(Buffer mem) override
	{
		if (!mem) return;
		DeviceMemRecord* record = resolve_mem_record(mem, "release_buffer");
		if (!record) return;
		current();
		m_total_allocated -= record->held();
		if (record->sparse) {
			/* freeing waits for pending work, but unmapping does not */
			cu_check(driver().cuCtxSynchronize(), "release_buffer");
			for (size_t i = 0; i < record->sparse->committed.size(); ++i)
				if (record->sparse->committed[i])
					unmap_chunk(*record, i);
			driver().cuMemAddressFree(record->ptr, record->size);
		} else {
			driver().cuMemFree(record->ptr);
		}
		record->ptr = 0;
		record->size = 0;
		record->sparse.reset();
		record->generation++;
		m_free_mem_slots.push_back(handle_slot(mem.id));
	}

	/* ---- Sparse buffers ---- */

	Buffer reserve_buffer(size_t size, MemFlag flags) override
	{
		(void)flags;
		const size_t chunk = device_info.sparse_chunk_bytes;
		if (chunk == 0) {
			HUSK_ERROR("reserve_buffer: driver has no virtual memory management");
			return {};
		}
		current();
		const size_t range = (size + chunk - 1) / chunk * chunk;
		CUdeviceptr ptr = 0;
		if (!cu_check(driver().cuMemAddressReserve(&ptr, range, 0, 0, 0), "reserve_buffer"))
			return {};
		return store_mem(ptr, range, new SparseChunks(chunk, size));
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

	bool map_chunk(DeviceMemRecord& record, size_t i)
	{
		DriverApi& cu = driver();
		SparseChunks& sparse = *record.sparse;
		const CUmemAllocationProp prop = sparse_prop(m_device);
		const CUdeviceptr ptr = record.ptr + i * sparse.chunk;
		CUmemGenericAllocationHandle handle = 0;
		if (!cu_check(cu.cuMemCreate(&handle, sparse.chunk, &prop, 0), "commit_buffer"))
			return false;
		if (!cu_check(cu.cuMemMap(ptr, sparse.chunk, 0, handle, 0), "commit_buffer")) {
			cu.cuMemRelease(handle);
			return false;
		}
		CUmemAccessDesc access = {};
		access.location = prop.location;
		access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
		if (!cu_check(cu.cuMemSetAccess(ptr, sparse.chunk, &access, 1), "commit_buffer")) {
			cu.cuMemUnmap(ptr, sparse.chunk);
			cu.cuMemRelease(handle);
			return false;
		}
		sparse.handles[i] = handle;
		sparse.committed[i] = 1;
		return true;
	}

	void unmap_chunk(DeviceMemRecord& record, size_t i)
	{
		SparseChunks& sparse = *record.sparse;
		driver().cuMemUnmap(record.ptr + i * sparse.chunk, sparse.chunk);
		driver().cuMemRelease(sparse.handles[i]);
		sparse.handles[i] = 0;
		sparse.committed[i] = 0;
	}

	bool commit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		DeviceMemRecord* record = resolve_sparse(mem, offset, size, &first, &end, "commit_buffer");
		if (!record) return false;
		current();
		for (size_t i = first; i < end; ++i) {
			if (record->sparse->committed[i])
				continue;
			if (!map_chunk(*record, i))
				return false;
			m_total_allocated += record->sparse->bytes(i);
		}
		return true;
	}

	bool decommit_buffer(Buffer mem, size_t offset, size_t size) override
	{
		size_t first, end;
		DeviceMemRecord* record = resolve_sparse(mem, offset, size, &first, &end, "decommit_buffer");
		if (!record) return false;
		current();
		cu_check(driver().cuCtxSynchronize(), "decommit_buffer");
		for (size_t i = first; i < end; ++i) {
			if (!record->sparse->committed[i])
				continue;
			m_total_allocated -= record->sparse->bytes(i);
			unmap_chunk(*record, i);
		}
		return true;
	}

	size_t committed_bytes(Buffer mem) override
	{
		DeviceMemRecord* record = resolve_mem_record(mem, "committed_bytes");
		return record && record->sparse ? record->sparse->committed_bytes() : 0;
	}

	size_t total_allocated() const override
	{
		return m_total_allocated;
	}

	size_t buffer_size(Buffer mem) override
	{
		const uint32_t slot = handle_slot(mem.id);
		const bool live = slot < m_mems.size() && m_mems[slot].ptr &&
			m_mems[slot].generation == handle_generation(mem.id);
		return live ? m_mems[slot].size : 0;
	}

	/* ---- Queue ---- */

	void flush() override
	{
		/* dispatches and copies submit immediately; nothing is held back */
	}

	void finish() override
	{
		current();
		cu_check(driver().cuCtxSynchronize(), "finish");
	}

	void finish_transfers() override
	{
		current();
		cu_check(driver().cuStreamSynchronize(m_transfer_stream), "finish_transfers");
	}
};

} /* anonymous namespace */

/* ---- Factory ---- */

BackendDevice* cuda_create_device(int index)
{
	if (!driver_ready()) {
		HUSK_ERROR("cuda_create_device: no CUDA driver");
		return nullptr;
	}
	std::vector<DeviceInfo> infos;
	cuda_enumerate(infos);
	if (index < 0 || index >= (int)infos.size()) {
		HUSK_ERROR("cuda_create_device: invalid index %d", index);
		return nullptr;
	}
	CudaDevice* device = new CudaDevice();
	device->device_info = infos[(size_t)index];
	if (!device->initialize(index)) {
		delete device;
		return nullptr;
	}
	return device;
}

} /* namespace husk */
