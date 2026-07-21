#include "husk/husk.hpp"
#include "backend.h"

#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace husk {

/* ---- Logging ---- */

static void default_log(LogLevel level, const char* message)
{
	fprintf(stderr, "husk %s: %s\n", level == LogLevel::ERROR ? "error" : "info", message);
}

static LogFn g_log = default_log;

void set_log_callback(LogFn fn)
{
	g_log = fn;
}

static void log_va(LogLevel level, const char* fmt, va_list args)
{
	if (!g_log) return;
	char buffer[1024];
	vsnprintf(buffer, sizeof(buffer), fmt, args);
	g_log(level, buffer);
}

void log_info(const char* fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	log_va(LogLevel::INFO, fmt, args);
	va_end(args);
}

void log_error(const char* fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	log_va(LogLevel::ERROR, fmt, args);
	va_end(args);
}

/* ---- Shared helpers ---- */

std::string read_file_string(const std::string& path)
{
	std::ifstream file(path);
	if (!file.is_open())
		return "";
	std::ostringstream ss;
	ss << file.rdbuf();
	return ss.str();
}

std::string module_directory()
{
#ifdef _WIN32
	HMODULE module = nullptr;
	GetModuleHandleExA(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
		GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		(LPCSTR)&set_log_callback, &module);
	char path[MAX_PATH] = {};
	GetModuleFileNameA(module, path, sizeof(path));
	return std::filesystem::path(path).parent_path().string();
#else
	Dl_info info = {};
	dladdr((void*)&set_log_callback, &info);
	if (!info.dli_fname) return "";
	return std::filesystem::path(info.dli_fname).parent_path().string();
#endif
}

/* ---- Runtime ---- */

class Runtime::Imp {
public:
	std::vector<DeviceInfo> infos;
	/* per device: backend factory plus its backend-local index */
	std::vector<BackendDevice* (*)(int)> factories;
	std::vector<int> local_indices;

	void add_backend(void (*enumerate)(std::vector<DeviceInfo>&),
	                 BackendDevice* (*create)(int))
	{
		std::vector<DeviceInfo> found;
		enumerate(found);
		for (DeviceInfo& info : found) {
			local_indices.push_back(info.enum_index);
			info.enum_index = (int)infos.size();
			infos.push_back(info);
			factories.push_back(create);
		}
	}
};

Runtime::Runtime() : imp(new Imp())
{
#ifdef HUSK_HAVE_OPENCL
	imp->add_backend(opencl_enumerate, opencl_create_device);
#endif
#ifdef HUSK_HAVE_METAL
	imp->add_backend(metal_enumerate, metal_create_device);
#endif
	if (imp->infos.empty())
		log_error("no compute devices available");
}

Runtime::~Runtime()
{
	delete imp;
}

int Runtime::device_count() const
{
	return (int)imp->infos.size();
}

const DeviceInfo& Runtime::device(int index) const
{
	return imp->infos[(size_t)index];
}

Device* Runtime::create_device(const DeviceInfo& info)
{
	if (info.enum_index < 0 || info.enum_index >= (int)imp->infos.size()) {
		log_error("create_device: invalid device (enum_index %d)", info.enum_index);
		return nullptr;
	}

	BackendDevice* backend =
		imp->factories[(size_t)info.enum_index](imp->local_indices[(size_t)info.enum_index]);
	if (!backend)
		return nullptr;

	Device* device = new Device();
	device->imp = backend;
	return device;
}

Device* Runtime::create_default_device(DeviceType preferred)
{
	for (const DeviceInfo& info : imp->infos) {
		if (info.type == preferred)
			return create_device(info);
	}
	if (!imp->infos.empty()) {
		log_info("no device of preferred type; using '%s'", imp->infos[0].name);
		return create_device(imp->infos[0]);
	}
	log_error("no compute devices available");
	return nullptr;
}

/* ---- Device ---- */

Device::Device() : imp(nullptr) {}

Device::~Device()
{
	delete imp;
}

const DeviceInfo& Device::info() const
{
	return imp->info();
}

void Device::set_program_directory(const char* path)
{
	imp->set_program_directory(path);
}

bool Device::compile_program(const char* name, const char* source)
{
	return imp->compile_program(name, source);
}

bool Device::load_program_il(const char* name, const void* bytes, size_t size)
{
	return imp->load_program_il(name, bytes, size);
}

Kernel Device::get_kernel(const ProgramDesc& program, const char* kernel)
{
	if (!imp->ensure_program(program))
		return {};
	return imp->get_kernel(program.name, kernel);
}

bool Device::load_program(const ProgramDesc& program)
{
	if (!imp->ensure_program(program))
		return false;
	/* A directory override defers to the lazy path; force the build now. */
	if (!imp->has_program(program.name))
		return imp->load_program_from_directory(program.name);
	return true;
}

bool Device::load_programs(const ProgramTable& table)
{
	if (table.directory)
		imp->set_program_directory(table.directory);
	bool ok = true;
	for (int i = 0; i < table.count; ++i)
		ok = load_program(*table.programs[i]) && ok;
	return ok;
}

Kernel Device::get_kernel(const char* program, const char* kernel)
{
	return imp->get_kernel(program, kernel);
}

bool Device::set_kernel_arg(Kernel kernel, unsigned arg_index, const void* data, size_t size)
{
	return imp->set_kernel_arg(kernel, arg_index, data, size);
}

bool Device::set_mem_arg(Kernel kernel, unsigned& arg_index, Buffer mem)
{
	return imp->set_mem_arg(kernel, arg_index, mem);
}

bool Device::run_kernel(
	Kernel kernel,
	unsigned work_dim,
	const size_t* global_work_size,
	const size_t* local_work_size,
	const size_t* global_work_offset,
	Stream stream)
{
	return imp->run_kernel(kernel, work_dim,
		global_work_size, local_work_size, global_work_offset, stream);
}

Stream Device::create_stream()
{
	return imp->create_stream();
}

void Device::release_stream(Stream stream)
{
	imp->release_stream(stream);
}

Event Device::record_event(Stream stream)
{
	return imp->record_event(stream);
}

bool Device::wait_event(Stream stream, Event event)
{
	return imp->wait_event(stream, event);
}

bool Device::event_complete(Event event)
{
	return imp->event_complete(event);
}

void Device::release_event(Event event)
{
	imp->release_event(event);
}

void Device::finish(Stream stream)
{
	imp->finish_stream(stream);
}

Buffer Device::create_buffer(size_t size, MemFlag flags)
{
	return imp->create_buffer(size, flags);
}

Buffer Device::write_buffer(const void* data, size_t size, MemFlag flags)
{
	return imp->write_buffer(data, size, flags);
}

void Device::read_buffer(Buffer mem, void* data, size_t size)
{
	imp->read_buffer(mem, data, size);
}

bool Device::update_buffer(Buffer mem, const void* data, size_t size, size_t offset)
{
	return imp->update_buffer(mem, data, size, offset);
}

bool Device::update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset)
{
	return imp->update_buffer_async(mem, data, size, offset);
}

bool Device::copy_buffer(Buffer src, Buffer dst, size_t size, size_t src_offset, size_t dst_offset)
{
	return imp->copy_buffer(src, dst, size, src_offset, dst_offset);
}

bool Device::zero_buffer(Buffer mem, size_t size, size_t offset)
{
	return imp->zero_buffer(mem, size, offset);
}

void Device::release_buffer(Buffer mem)
{
	imp->release_buffer(mem);
}

size_t Device::total_allocated() const
{
	return imp->total_allocated();
}

void Device::flush()
{
	imp->flush();
}

void Device::finish()
{
	imp->finish();
}

void Device::finish_transfers()
{
	imp->finish_transfers();
}

} /* namespace husk */
