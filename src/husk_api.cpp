#include "husk/husk.hpp"
#include "backend.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>
#include <vector>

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

bool file_is_current(const std::string& path, const std::string& relative_to)
{
	namespace fs = std::filesystem;
	std::error_code ec;
	if (!fs::exists(path, ec) || ec)
		return false;
	if (!fs::exists(relative_to, ec) || ec)
		return true;
	const fs::file_time_type time = fs::last_write_time(path, ec);
	if (ec)
		return false;
	const fs::file_time_type base = fs::last_write_time(relative_to, ec);
	return !ec && base <= time;
}

bool validating()
{
	static const bool on = [] {
		const char* value = getenv("HUSK_VALIDATE");
		return value && value[0] && value[0] != '0';
	}();
	return on;
}

/* ---- Argument and dispatch checks ---- */

/* Validates kernel arguments and dispatch sizes for every backend.
   Argument count, kind and size are checked when the program has
   argument lists. */
class DispatchCheck {
public:
	explicit DispatchCheck(BackendDevice& backend) : m_backend(backend) {}

	/* args is null for a kernel without an argument list. */
	void add_kernel(Kernel kernel, const std::string& full_name, const std::vector<KernelArg>* args);

	/* Checks a value argument. If align is 0, it is set to the declared
	   alignment. */
	bool set_value(Kernel kernel, unsigned index, size_t size, size_t* align);
	bool set_buffer(Kernel kernel, unsigned index, Buffer buffer);

	/* Checks that every argument is set, that its buffer has not been
	   released, and that the work size is valid. */
	bool ready(Kernel kernel, unsigned work_dim, const size_t* global, const size_t* local) const;

private:
	struct Argument {
		bool set = false;
		Buffer buffer;   /* null for value arguments */
	};
	struct Record {
		std::string name;
		bool declared = false;   /* true if args is valid */
		std::vector<KernelArg> args;
		size_t max_local = 0;
		std::vector<Argument> arguments;
	};

	BackendDevice& m_backend;
	std::unordered_map<uint64_t, Record> m_records;   /* by kernel id */

	/* Null for an invalid handle. The backend reports the error. */
	Record* find(Kernel kernel);
	/* Logs an error and returns false if the index is out of range. */
	static bool has_argument(const Record& record, unsigned index);
	static void stage(Record& record, unsigned index, Buffer buffer);
	static std::string describe(const Record& record, size_t index);
};

void DispatchCheck::add_kernel(Kernel kernel, const std::string& full_name, const std::vector<KernelArg>* args)
{
	if (m_records.count(kernel.id))
		return;
	Record record;
	record.name = full_name;
	record.max_local = m_backend.kernel_max_local_size(kernel);
	if (args) {
		record.declared = true;
		record.args = *args;
		record.arguments.resize(args->size());
	}
	m_records.emplace(kernel.id, record);
}

DispatchCheck::Record* DispatchCheck::find(Kernel kernel)
{
	const auto it = m_records.find(kernel.id);
	return it == m_records.end() ? nullptr : &it->second;
}

/* Formats an argument for messages, e.g. "argument 1, 'scale'". */
std::string DispatchCheck::describe(const Record& record, size_t index)
{
	std::string out = record.name + ": argument " + std::to_string(index);
	if (record.declared)
		out += ", '" + record.args[index].name + "',";
	return out;
}

bool DispatchCheck::has_argument(const Record& record, unsigned index)
{
	if (!record.declared || index < record.arguments.size())
		return true;
	log_error("%s: argument %u is out of range; the kernel has %zu arguments",
		record.name.c_str(), index, record.arguments.size());
	return false;
}

void DispatchCheck::stage(Record& record, unsigned index, Buffer buffer)
{
	if (index >= record.arguments.size())
		record.arguments.resize(index + 1);
	record.arguments[index] = { true, buffer };
}

bool DispatchCheck::set_value(Kernel kernel, unsigned index, size_t size, size_t* align)
{
	Record* record = find(kernel);
	if (!record)
		return true;
	if (!has_argument(*record, index))
		return false;
	if (record->declared) {
		const KernelArg& info = record->args[index];
		if (info.is_buffer) {
			log_error("%s is a buffer of %s, not a value",
				describe(*record, index).c_str(), info.type.c_str());
			return false;
		}
		if (size != info.size) {
			log_error("%s is a %s (%zu bytes), but the value has %zu bytes",
				describe(*record, index).c_str(), info.type.c_str(), info.size, size);
			return false;
		}
		if (*align == 0)
			*align = info.align;
	}
	stage(*record, index, {});
	return true;
}

bool DispatchCheck::set_buffer(Kernel kernel, unsigned index, Buffer buffer)
{
	Record* record = find(kernel);
	if (!record)
		return true;
	if (!has_argument(*record, index))
		return false;
	if (record->declared) {
		const KernelArg& info = record->args[index];
		if (!info.is_buffer) {
			log_error("%s is a %s, not a buffer",
				describe(*record, index).c_str(), info.type.c_str());
			return false;
		}
		const size_t size = m_backend.buffer_size(buffer);
		if (size && size < info.size) {
			log_error("%s is a buffer of %s (%zu bytes each), but the buffer has %zu bytes",
				describe(*record, index).c_str(), info.type.c_str(), info.size, size);
			return false;
		}
	}
	stage(*record, index, buffer);
	return true;
}

bool DispatchCheck::ready(Kernel kernel, unsigned work_dim,
                          const size_t* global, const size_t* local) const
{
	const auto it = m_records.find(kernel.id);
	if (it == m_records.end())
		return true;
	const Record& record = it->second;
	bool ok = true;
	for (size_t i = 0; i < record.arguments.size(); ++i) {
		const Argument& argument = record.arguments[i];
		const char* problem =
			!argument.set ? "is not set" :
			argument.buffer && !m_backend.buffer_size(argument.buffer)
				? "is a buffer that has been released" : nullptr;
		if (problem) {
			log_error("%s %s", describe(record, i).c_str(), problem);
			ok = false;
		}
	}
	if (work_dim < 1 || work_dim > 3 || !global) {
		log_error("%s: work_dim is %u; it must be 1, 2 or 3", record.name.c_str(), work_dim);
		return false;
	}
	size_t items = 1;
	for (unsigned d = 0; local && d < work_dim; ++d)
		items *= local[d];
	if (items == 0 || (record.max_local && items > record.max_local)) {
		log_error("%s: local size is %zu items; the limit is %zu",
			record.name.c_str(), items, record.max_local);
		return false;
	}
	return ok;
}

KernelArgs read_kernel_args(const std::string& translation)
{
	static const std::string HEADER = "/* husk kernel arguments\n";
	KernelArgs kernels;
	const size_t at = translation.rfind(HEADER);
	if (at == std::string::npos)
		return kernels;

	std::istringstream lines(translation.substr(at + HEADER.size()));
	std::vector<KernelArg>* args = nullptr;
	for (std::string line; std::getline(lines, line) && line != "*/"; ) {
		std::istringstream words(line);
		std::string kind, name;
		words >> kind >> name;
		if (kind == "kernel") {
			args = &kernels[name];
		} else if (args) {
			KernelArg arg;
			arg.name = name;
			arg.is_buffer = kind == "buffer";
			words >> arg.size >> arg.align >> std::ws;
			std::getline(words, arg.type);
			args->push_back(arg);
		}
	}
	return kernels;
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
#ifdef HUSK_HAVE_CUDA
	imp->add_backend(cuda_enumerate, cuda_create_device);
#endif
#ifdef HUSK_HAVE_NATIVE
	/* last, so that a GPU is the default device if there is one */
	imp->add_backend(native_enumerate, native_create_device);
#endif
#ifdef HUSK_HAVE_ISPC
	imp->add_backend(ispc_enumerate, ispc_create_device);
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
	device->check = new DispatchCheck(*backend);
	device->init_prof_dump();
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

/* HUSK_PROF_DUMP sink: raw drained records plus a rollup at teardown.
   Truncated per run so repeated captures replace, never accumulate. */
class Device::ProfDump {
public:
	FILE* file = nullptr;

	struct Agg { uint64_t exec_ns = 0, max_ns = 0, queue_ns = 0; int n = 0; };
	std::map<std::string, Agg> per_kernel;
	uint64_t zone_totals[PROF_ZONE_COUNT] = {};
	int zone_count = 0;
	uint64_t drains = 0;

	explicit ProfDump(const char* path)
	{
		file = fopen(path, "w");
		if (!file)
			log_error("HUSK_PROF_DUMP: cannot write %s", path);
	}

	void write_records(const DispatchRecord* records, int count)
	{
		for (int i = 0; i < count; ++i) {
			const DispatchRecord& r = records[i];
			fprintf(file,
				"disp\t%llu\t%s\t%llu\t%zu\t%zu\t%llu\t%llu\t%llu\n",
				(unsigned long long)r.sequence, r.kernel,
				(unsigned long long)r.stream, r.work_offset, r.work_size,
				(unsigned long long)r.queue_ns,
				(unsigned long long)r.start_ns,
				(unsigned long long)r.end_ns);
			Agg& agg = per_kernel[r.kernel];
			const uint64_t exec = r.end_ns - r.start_ns;
			agg.exec_ns += exec;
			agg.max_ns = exec > agg.max_ns ? exec : agg.max_ns;
			agg.queue_ns += r.queue_ns;
			agg.n++;
		}
		if (count)
			fflush(file);
	}

	void write_zones(const unsigned* zones, int count)
	{
		fprintf(file, "zones\t%llu", (unsigned long long)drains++);
		for (int i = 0; i < count; ++i) {
			fprintf(file, "\t%u", zones[i]);
			if (i < PROF_ZONE_COUNT)
				zone_totals[i] += zones[i];
		}
		fputc('\n', file);
		zone_count = count > zone_count ? count : zone_count;
	}

	void write_rollup()
	{
		fprintf(file, "# rollup: kernel n exec_ms max_ms queue_ms\n");
		for (const auto& entry : per_kernel) {
			const Agg& agg = entry.second;
			fprintf(file, "kernel\t%s\t%d\t%.3f\t%.3f\t%.3f\n",
				entry.first.c_str(), agg.n,
				agg.exec_ns / 1e6, agg.max_ns / 1e6, agg.queue_ns / 1e6);
		}
		if (zone_count) {
			fprintf(file, "zones_total");
			for (int i = 0; i < zone_count; ++i)
				fprintf(file, "\t%llu", (unsigned long long)zone_totals[i]);
			fputc('\n', file);
		}
	}
};

Device::Device() : imp(nullptr) {}

BackendDevice* device_backend(Device& device)
{
	return device.imp;
}

void Device::init_prof_dump()
{
	const char* path = getenv("HUSK_PROF_DUMP");
	if (!path || !path[0])
		return;
	dump = new ProfDump(path);
	if (!dump->file) {
		delete dump;
		dump = nullptr;
		return;
	}
	imp->set_dispatch_profiling(true);
}

Device::~Device()
{
	if (dump) {
		/* whatever completed but was never drained */
		DispatchRecord records[256];
		int count;
		while ((count = imp->drain_dispatch_records(records, 256)) > 0)
			dump->write_records(records, count);
		dump->write_rollup();
		fclose(dump->file);
		delete dump;
	}
	delete check;
	delete imp;
}

bool Device::failed() const
{
	return imp->fault()->raised();
}

bool Device::usable(const char* operation) const
{
	if (!imp->fault()->raised())
		return true;
	log_error("%s refused: the device failed earlier (%s); delete it and create another",
		operation, imp->fault()->reason().c_str());
	return false;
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
	return get_kernel(program.name, kernel);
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

/* False for a program excluded from the backend at build time. */
static bool built_for(const ProgramDesc& program, Api api)
{
	const bool embedded =
		api == Api::OPENCL ? program.opencl != nullptr :
		api == Api::METAL ? program.msl != nullptr :
		api == Api::CUDA ? program.cuda != nullptr :
		api == Api::ISPC ? program.ispc != nullptr : program.native != nullptr;
	return embedded || program.il;
}

bool Device::load_programs(const ProgramTable& table)
{
	if (table.directory)
		imp->set_program_directory(table.directory);
	bool ok = true;
	for (int i = 0; i < table.count; ++i) {
		const ProgramDesc& program = *table.programs[i];
		if (!table.directory && !built_for(program, info().api)) {
			log_info("program '%s' was not built for this backend", program.name);
			continue;
		}
		ok = load_program(program) && ok;
	}
	return ok;
}

Kernel Device::get_kernel(const char* program, const char* kernel)
{
	const Kernel handle = imp->get_kernel(program, kernel);
	if (handle)
		check->add_kernel(handle, std::string(program) + "::" + kernel,
			imp->kernel_args(program, kernel));
	return handle;
}

bool Device::set_kernel_arg(Kernel kernel, unsigned arg_index, const void* data,
                            size_t size, size_t align)
{
	return check->set_value(kernel, arg_index, size, &align) &&
		imp->set_kernel_arg(kernel, arg_index, data, size, align);
}

bool Device::set_mem_arg(Kernel kernel, unsigned& arg_index, Buffer mem)
{
	return check->set_buffer(kernel, arg_index, mem) &&
		imp->set_mem_arg(kernel, arg_index, mem);
}

bool Device::run_kernel(
	Kernel kernel,
	unsigned work_dim,
	const size_t* global_work_size,
	const size_t* local_work_size,
	const size_t* global_work_offset,
	Stream stream)
{
	if (!usable("run_kernel") ||
	    !check->ready(kernel, work_dim, global_work_size, local_work_size))
		return false;
	for (unsigned d = 0; d < work_dim; ++d)
		if (global_work_size[d] == 0)
			return true;   /* nothing to run */
	return imp->run_kernel(kernel, work_dim,
		global_work_size, local_work_size, global_work_offset, stream);
}

bool Device::run_kernel_indirect(
	Kernel kernel,
	unsigned work_dim,
	Buffer args,
	size_t offset,
	const size_t* max_global_work_size,
	const size_t* local_work_size,
	Stream stream)
{
	if (!usable("run_kernel_indirect") ||
	    !check->ready(kernel, work_dim, max_global_work_size, local_work_size))
		return false;
	return imp->run_kernel_indirect(kernel, work_dim, args, offset,
		max_global_work_size, local_work_size, stream);
}

size_t Device::kernel_max_local_size(Kernel kernel)
{
	return imp->kernel_max_local_size(kernel);
}

bool Device::set_dispatch_profiling(bool enabled)
{
	return imp->set_dispatch_profiling(enabled);
}

int Device::drain_dispatch_records(DispatchRecord* out, int capacity)
{
	const int count = imp->drain_dispatch_records(out, capacity);
	if (dump && count > 0)
		dump->write_records(out, count);
	return count;
}

bool Device::drain_profile_counters(unsigned* out, int count)
{
	if (!imp->drain_profile_counters(out, count))
		return false;
	if (dump)
		dump->write_zones(out, count);
	return true;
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
	return usable("wait_event") && imp->wait_event(stream, event);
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
	return usable("create_buffer") ? imp->create_buffer(size, flags) : Buffer{};
}

Buffer Device::write_buffer(const void* data, size_t size, MemFlag flags)
{
	return usable("write_buffer") ? imp->write_buffer(data, size, flags) : Buffer{};
}

Buffer Device::share_buffer(void* data, size_t size, MemFlag flags)
{
	if (!usable("share_buffer"))
		return {};
	const size_t align = info().share_alignment;
	if (align == 0) {
		log_error("share_buffer: this device cannot share host memory");
		return {};
	}
	if (!data || size == 0 || (uintptr_t)data % align || size % align) {
		log_error("share_buffer: %p, %zu bytes, are not multiples of %zu", data, size, align);
		return {};
	}
	return imp->share_buffer(data, size, flags);
}

void* Device::host_pointer(Buffer mem)
{
	return usable("host_pointer") ? imp->host_pointer(mem) : nullptr;
}

void Device::read_buffer(Buffer mem, void* data, size_t size)
{
	if (usable("read_buffer"))
		imp->read_buffer(mem, data, size);
}

bool Device::update_buffer(Buffer mem, const void* data, size_t size, size_t offset)
{
	return usable("update_buffer") && imp->update_buffer(mem, data, size, offset);
}

bool Device::update_buffer_async(Buffer mem, const void* data, size_t size, size_t offset)
{
	return usable("update_buffer_async") && imp->update_buffer_async(mem, data, size, offset);
}

bool Device::copy_buffer(Buffer src, Buffer dst, size_t size, size_t src_offset, size_t dst_offset)
{
	return usable("copy_buffer") && imp->copy_buffer(src, dst, size, src_offset, dst_offset);
}

bool Device::zero_buffer(Buffer mem, size_t size, size_t offset)
{
	return usable("zero_buffer") && imp->zero_buffer(mem, size, offset);
}

void Device::release_buffer(Buffer mem)
{
	imp->release_buffer(mem);
}

size_t Device::total_allocated() const
{
	return imp->total_allocated();
}

Buffer Device::reserve_buffer(size_t size, MemFlag flags)
{
	return usable("reserve_buffer") ? imp->reserve_buffer(size, flags) : Buffer{};
}

bool Device::commit_buffer(Buffer mem, size_t offset, size_t size)
{
	return usable("commit_buffer") && imp->commit_buffer(mem, offset, size);
}

bool Device::decommit_buffer(Buffer mem, size_t offset, size_t size)
{
	return usable("decommit_buffer") && imp->decommit_buffer(mem, offset, size);
}

size_t Device::committed_bytes(Buffer mem)
{
	return imp->committed_bytes(mem);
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
