#include "rt_backend.h"
#include "../../husk_cuda.h"

#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace husk { namespace rt {

namespace {

struct AccelRecord {
	OptixTraversableHandle handle;
	CUdeviceptr buffer;
	uint32_t generation;
};

/* A __kernel_rt entry as an OptiX pipeline: raygen, an empty miss and
   one hit group serving every geometry, since built-in triangles skip
   the intersection program. */
struct Pipeline {
	OptixModule module = nullptr;
	OptixProgramGroup groups[3] = {};
	OptixPipeline pipeline = nullptr;
	CUdeviceptr sbt_records = 0;
	OptixShaderBindingTable sbt = {};
	CUdeviceptr params = 0;
	size_t params_capacity = 0;
};

struct SbtRecord {
	alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

/* HUSK_OPTIX_VALIDATE=1 turns on OptiX validation: exceptions
   reported by name, at a large cost. */
static bool validating()
{
	static const bool on = husk::validating() || getenv("HUSK_OPTIX_VALIDATE");
	return on;
}

static void optix_log(unsigned level, const char* tag, const char* message, void*)
{
	if (level <= 2)
		log_error("optix %s: %s", tag, message);
	else
		log_info("optix %s: %s", tag, message);
}

static bool ox_check(OptixResult result, const char* operation, const char* log = nullptr)
{
	if (result == OPTIX_SUCCESS)
		return true;
	if (log && log[0])
		log_error("%s: %s\n%s", operation, optixGetErrorString(result), log);
	else
		log_error("%s: %s", operation, optixGetErrorString(result));
	return false;
}

static bool ptx_defines(const std::string& ptx, const char* name)
{
	const std::string token = std::string(".entry ") + name;
	size_t pos = 0;
	while ((pos = ptx.find(token, pos)) != std::string::npos) {
		pos += token.size();
		if (pos < ptx.size() && (ptx[pos] == '(' || ptx[pos] == ' ' || ptx[pos] == '\n'))
			return true;
	}
	return false;
}

static unsigned build_flags(unsigned flags)
{
	/* OptiX has no low-memory build. It refuses fast trace together with fast build. */
	return (flags & BUILD_FAST_BUILD ? OPTIX_BUILD_FLAG_PREFER_FAST_BUILD
	                                 : OPTIX_BUILD_FLAG_PREFER_FAST_TRACE)
	     | (flags & BUILD_ALLOW_COMPACTION ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : 0u);
}

class OptixRt final : public Backend, public cuda::Launcher {
public:
	cuda::Context* ctx;
	OptixDeviceContext m_context = nullptr;
	std::vector<AccelRecord> m_records;   /* id = slot + 1, generation above */
	std::vector<uint32_t> m_free_slots;
	std::unordered_map<std::string, Pipeline> m_pipelines;   /* program::kernel */

	explicit OptixRt(cuda::Context* context) : ctx(context) {}

	bool initialize()
	{
		if (!ox_check(optixInit(), "rt: optixInit"))
			return false;
		OptixDeviceContextOptions options = {};
		options.logCallbackFunction = optix_log;
		options.logCallbackLevel = validating() ? 4 : 3;
		if (validating())
			options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
		if (!ox_check(optixDeviceContextCreate(ctx->context(), &options, &m_context),
		              "rt: optixDeviceContextCreate"))
			return false;
		ctx->set_launcher(this);
		return true;
	}

	~OptixRt() override
	{
		ctx->set_launcher(nullptr);
		for (auto& entry : m_pipelines)
			destroy_pipeline(entry.second);
		for (AccelRecord& r : m_records)
			if (r.buffer)
				ctx->retire({}, r.buffer);
		if (m_context)
			optixDeviceContextDestroy(m_context);
	}

	Accel store(OptixTraversableHandle handle, CUdeviceptr buffer)
	{
		uint32_t slot;
		if (!m_free_slots.empty()) {
			slot = m_free_slots.back();
			m_free_slots.pop_back();
			m_records[slot].handle = handle;
			m_records[slot].buffer = buffer;
		} else {
			m_records.push_back(AccelRecord{ handle, buffer, 0 });
			slot = (uint32_t)m_records.size() - 1;
		}
		return { ((uint64_t)m_records[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	AccelRecord* resolve(Accel handle, const char* operation)
	{
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_records.size() ||
		    !m_records[slot - 1].buffer || m_records[slot - 1].generation != generation) {
			log_error("%s: invalid acceleration structure handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_records[slot - 1];
	}

	Accel build(const OptixBuildInput* inputs, unsigned count, Stream stream,
	            unsigned flags, const char* operation)
	{
		CUstream s = ctx->stream(stream);
		if (!s)
			return {};
		OptixAccelBuildOptions options = {};
		options.buildFlags = build_flags(flags);
		options.operation = OPTIX_BUILD_OPERATION_BUILD;
		OptixAccelBufferSizes sizes = {};
		if (!ox_check(optixAccelComputeMemoryUsage(m_context, &options, inputs, count, &sizes),
		              operation))
			return {};

		const CUdeviceptr temp = sizes.tempSizeInBytes ? ctx->alloc(sizes.tempSizeInBytes) : 0;
		const CUdeviceptr output = ctx->alloc(sizes.outputSizeInBytes);
		if ((sizes.tempSizeInBytes && !temp) || !output) {
			log_error("%s: allocation of %llu bytes failed", operation,
				(unsigned long long)(sizes.outputSizeInBytes + sizes.tempSizeInBytes));
			ctx->retire(stream, temp);
			ctx->retire(stream, output);
			return {};
		}
		OptixTraversableHandle handle = 0;
		const bool ok = ox_check(optixAccelBuild(m_context, s, &options, inputs, count,
			temp, sizes.tempSizeInBytes, output, sizes.outputSizeInBytes,
			&handle, nullptr, 0), operation);
		ctx->retire(stream, temp);
		if (!ok) {
			ctx->retire(stream, output);
			return {};
		}
		return store(handle, output);
	}

	Accel build_blas(const Geometry* geometry, int count, Stream stream, unsigned build_flags) override
	{
		std::vector<OptixBuildInput> inputs((size_t)count);
		std::vector<CUdeviceptr> addresses((size_t)count);
		std::vector<unsigned> flags((size_t)count);
		for (int i = 0; i < count; ++i) {
			const Geometry& g = geometry[i];
			const CUdeviceptr data = ctx->pointer(g.data);
			if (!data) {
				log_error("rt::build_blas: geometry %d has no data buffer", i);
				return {};
			}
			addresses[(size_t)i] = data + g.data_offset;
			flags[(size_t)i] = g.opaque ? OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT
			                            : OPTIX_GEOMETRY_FLAG_NONE;
			OptixBuildInput& input = inputs[(size_t)i];
			memset(&input, 0, sizeof(input));
			if (g.kind == GeometryKind::TRIANGLES) {
				input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
				OptixBuildInputTriangleArray& t = input.triangleArray;
				t.vertexBuffers = &addresses[(size_t)i];
				t.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
				t.vertexStrideInBytes = (unsigned)(g.stride ? g.stride : 12);
				if (g.indices) {
					const CUdeviceptr indices = ctx->pointer(g.indices);
					if (!indices) {
						log_error("rt::build_blas: geometry %d has an invalid index buffer", i);
						return {};
					}
					t.indexBuffer = indices + g.index_offset;
					t.numIndexTriplets = g.count;
					t.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
					t.indexStrideInBytes = 12;
					t.numVertices = g.vertices;
				} else {
					t.numVertices = g.count * 3;
				}
				t.flags = &flags[(size_t)i];
				t.numSbtRecords = 1;
			} else {
				input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
				OptixBuildInputCustomPrimitiveArray& b = input.customPrimitiveArray;
				b.aabbBuffers = &addresses[(size_t)i];
				b.numPrimitives = g.count;
				b.strideInBytes = (unsigned)(g.stride ? g.stride : 24);
				b.flags = &flags[(size_t)i];
				b.numSbtRecords = 1;
			}
		}
		return build(inputs.data(), (unsigned)count, stream, build_flags, "rt::build_blas");
	}

	Accel build_tlas(const Instance* instances, int count,
	                 const Accel* blas, int blas_count, Stream stream, unsigned flags) override
	{
		std::vector<OptixTraversableHandle> handles((size_t)blas_count);
		for (int i = 0; i < blas_count; ++i) {
			AccelRecord* record = resolve(blas[i], "rt::build_tlas");
			if (!record) return {};
			handles[(size_t)i] = record->handle;
		}
		std::vector<OptixInstance> records((size_t)count);
		for (int i = 0; i < count; ++i) {
			const Instance& inst = instances[i];
			if (inst.blas >= (unsigned)blas_count) {
				log_error("rt::build_tlas: instance %d names structure %u of %d",
					i, inst.blas, blas_count);
				return {};
			}
			OptixInstance& o = records[(size_t)i];
			memset(&o, 0, sizeof(o));
			for (int r = 0; r < 3; ++r)   /* column-major in, row-major out */
				for (int c = 0; c < 4; ++c)
					o.transform[r * 4 + c] = inst.transform[c * 3 + r];
			o.instanceId = inst.user_id;
			o.sbtOffset = 0;
			o.visibilityMask = inst.mask & 0xffu;
			o.flags = inst.opacity == Opacity::OPAQUE ? OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT
			        : inst.opacity == Opacity::NON_OPAQUE ? OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT
			        : OPTIX_INSTANCE_FLAG_NONE;
			o.traversableHandle = handles[inst.blas];
		}

		const size_t bytes = records.size() * sizeof(OptixInstance);
		CUdeviceptr instance_buffer = 0;
		if (bytes) {
			instance_buffer = ctx->alloc(bytes);
			if (!instance_buffer || !ctx->upload(instance_buffer, records.data(), bytes, stream)) {
				log_error("rt::build_tlas: instance buffer upload failed");
				ctx->retire(stream, instance_buffer);
				return {};
			}
		}
		OptixBuildInput input;
		memset(&input, 0, sizeof(input));
		input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
		input.instanceArray.instances = instance_buffer;
		input.instanceArray.numInstances = (unsigned)count;
		const Accel result = build(&input, 1, stream, flags, "rt::build_tlas");
		ctx->retire(stream, instance_buffer);
		return result;
	}

	bool compact(Accel* accels, int count, Stream stream) override
	{
		CUstream s = ctx->stream(stream);
		const CUdeviceptr emitted = s ? ctx->alloc((size_t)count * 8) : 0;
		if (!emitted) {
			log_error("rt::compact: buffer allocation failed");
			return false;
		}
		bool ok = true;
		for (int i = 0; ok && i < count; ++i) {
			const AccelRecord* record = resolve(accels[i], "rt::compact");
			OptixAccelEmitDesc desc = {};
			desc.result = emitted + (CUdeviceptr)i * 8;
			desc.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
			ok = record && ox_check(optixAccelEmitProperty(m_context, s, record->handle, &desc),
				"rt::compact");
		}
		std::vector<uint64_t> bytes((size_t)count);
		ok = ok && ctx->download(bytes.data(), emitted, bytes.size() * 8, stream) && ctx->finish(stream);
		ctx->retire(stream, emitted);
		for (int i = 0; ok && i < count; ++i) {
			const AccelRecord from = *resolve(accels[i], "rt::compact");
			const CUdeviceptr buffer = ctx->alloc((size_t)bytes[(size_t)i]);
			OptixTraversableHandle handle = 0;
			ok = buffer && ox_check(optixAccelCompact(m_context, s, from.handle, buffer,
				(size_t)bytes[(size_t)i], &handle), "rt::compact");
			if (!ok) {
				ctx->retire(stream, buffer);
				break;
			}
			forget(accels[i]);
			ctx->retire(stream, from.buffer);
			accels[i] = store(handle, buffer);
		}
		return ok;
	}

	bool inline_queries() override { return false; }

	uint64_t handle(Accel accel) override
	{
		AccelRecord* record = resolve(accel, "rt::handle");
		return record ? record->handle : 0;
	}

	void release(Accel accel) override
	{
		AccelRecord* record = resolve(accel, "rt::release");
		if (!record) return;
		ctx->retire({}, record->buffer);
		forget(accel);
	}

	/* Invalidates a handle that resolves. */
	void forget(Accel accel)
	{
		AccelRecord& record = m_records[(size_t)(accel.id & 0xffffffffu) - 1];
		record.buffer = 0;
		record.handle = 0;
		record.generation++;
		m_free_slots.push_back((uint32_t)(accel.id & 0xffffffffu) - 1);
	}

	/* ---- Launcher ---- */

	/* The kernel tool gives a __kernel_rt entry this name. */
	bool claims(const char* program, const char* kernel, const std::string& source) override
	{
		(void)program;
		const std::string token = std::string("__raygen__") + kernel;
		size_t pos = 0;
		while ((pos = source.find(token, pos)) != std::string::npos) {
			pos += token.size();
			if (pos >= source.size() ||
			    !(isalnum((unsigned char)source[pos]) || source[pos] == '_'))
				return true;
		}
		return false;
	}

	void destroy_pipeline(Pipeline& p)
	{
		if (p.pipeline)
			optixPipelineDestroy(p.pipeline);
		for (OptixProgramGroup group : p.groups)
			if (group)
				optixProgramGroupDestroy(group);
		if (p.module)
			optixModuleDestroy(p.module);
		ctx->retire({}, p.sbt_records);
		ctx->retire({}, p.params);
		p = Pipeline();
	}

	bool create_pipeline(const cuda::Launch& launch, const std::string& key, Pipeline& p)
	{
		std::string ptx = ctx->prebuilt(launch.program, "optix.ptx");
		if (ptx.empty()) {
			/* the options of cmake/husk_ext_rt.cmake */
			const char* options[] = { "-DHUSK_OPTIX", "--relocatable-device-code=true" };
			std::vector<const char*> headers, names;
			for (int i = 0; i < optix_device_header_count; ++i) {
				headers.push_back(optix_device_headers[i].text);
				names.push_back(optix_device_headers[i].name);
			}
			ptx = ctx->compile(key.c_str(), launch.source->c_str(),
				options, 2, headers.data(), names.data(), (int)headers.size());
		}
		if (ptx.empty())
			return false;

		OptixModuleCompileOptions module_options = {};
		module_options.optLevel = validating() ? OPTIX_COMPILE_OPTIMIZATION_LEVEL_0
		                                      : OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
		module_options.debugLevel = validating() ? OPTIX_COMPILE_DEBUG_LEVEL_FULL
		                                         : OPTIX_COMPILE_DEBUG_LEVEL_DEFAULT;
		OptixPipelineCompileOptions pipeline_options = {};
		pipeline_options.traversableGraphFlags =
			OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
		pipeline_options.numPayloadValues = 2;     /* a pointer to per-ray state */
		pipeline_options.numAttributeValues = 2;   /* triangle barycentrics */
		pipeline_options.exceptionFlags = validating()
			? OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW | OPTIX_EXCEPTION_FLAG_TRACE_DEPTH
			: OPTIX_EXCEPTION_FLAG_NONE;
		const std::string params = std::string("__") + launch.kernel + "_launch";
		pipeline_options.pipelineLaunchParamsVariableName = params.c_str();
		pipeline_options.usesPrimitiveTypeFlags =
			OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

		char log[4096];
		size_t log_size = sizeof(log);
		if (!ox_check(optixModuleCreate(m_context, &module_options, &pipeline_options,
		                                ptx.data(), ptx.size(), log, &log_size, &p.module),
		              "rt: optixModuleCreate", log))
			return false;

		const std::string raygen = std::string("__raygen__") + launch.kernel;
		OptixProgramGroupDesc descs[3] = {};
		descs[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
		descs[0].raygen.module = p.module;
		descs[0].raygen.entryFunctionName = raygen.c_str();
		descs[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
		descs[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
		if (ptx_defines(ptx, "__closesthit__husk")) {
			descs[2].hitgroup.moduleCH = p.module;
			descs[2].hitgroup.entryFunctionNameCH = "__closesthit__husk";
		}
		if (ptx_defines(ptx, "__anyhit__husk")) {
			descs[2].hitgroup.moduleAH = p.module;
			descs[2].hitgroup.entryFunctionNameAH = "__anyhit__husk";
		}
		if (ptx_defines(ptx, "__intersection__husk")) {
			descs[2].hitgroup.moduleIS = p.module;
			descs[2].hitgroup.entryFunctionNameIS = "__intersection__husk";
		}
		OptixProgramGroupOptions group_options = {};
		log_size = sizeof(log);
		if (!ox_check(optixProgramGroupCreate(m_context, descs, 3, &group_options,
		                                      log, &log_size, p.groups),
		              "rt: optixProgramGroupCreate", log))
			return false;

		OptixPipelineLinkOptions link_options = {};
		link_options.maxTraceDepth = 1;
		log_size = sizeof(log);
		if (!ox_check(optixPipelineCreate(m_context, &pipeline_options, &link_options,
		                                  p.groups, 3, log, &log_size, &p.pipeline),
		              "rt: optixPipelineCreate", log))
			return false;

		OptixStackSizes stack = {};
		for (OptixProgramGroup group : p.groups)
			optixUtilAccumulateStackSizes(group, &stack, p.pipeline);
		unsigned from_traversal = 0, from_state = 0, continuation = 0;
		optixUtilComputeStackSizes(&stack, 1, 0, 0, &from_traversal, &from_state, &continuation);
		if (!ox_check(optixPipelineSetStackSize(p.pipeline, from_traversal, from_state,
		                                        continuation, 2),
		              "rt: optixPipelineSetStackSize"))
			return false;

		SbtRecord records[3];
		for (int i = 0; i < 3; ++i)
			optixSbtRecordPackHeader(p.groups[i], &records[i]);
		p.sbt_records = ctx->alloc(sizeof(records));
		if (!p.sbt_records ||
		    !ctx->upload(p.sbt_records, records, sizeof(records), launch.stream) ||
		    !ctx->finish(launch.stream))
			return false;
		p.sbt.raygenRecord = p.sbt_records;
		p.sbt.missRecordBase = p.sbt_records + sizeof(SbtRecord);
		p.sbt.missRecordStrideInBytes = sizeof(SbtRecord);
		p.sbt.missRecordCount = 1;
		p.sbt.hitgroupRecordBase = p.sbt_records + 2 * sizeof(SbtRecord);
		p.sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
		p.sbt.hitgroupRecordCount = 1;
		return true;
	}

	bool launch(const cuda::Launch& launch) override
	{
		const std::string key = std::string(launch.program) + "::" + launch.kernel;
		auto it = m_pipelines.find(key);
		if (it == m_pipelines.end()) {
			ctx->make_current();
			Pipeline p;
			if (!create_pipeline(launch, key, p)) {
				destroy_pipeline(p);
				return false;
			}
			it = m_pipelines.emplace(key, p).first;
		}
		Pipeline& p = it->second;
		CUstream s = ctx->stream(launch.stream);
		if (!s)
			return false;

		if (p.params_capacity < launch.params_size) {
			ctx->retire(launch.stream, p.params);
			p.params = ctx->alloc(launch.params_size);
			p.params_capacity = p.params ? launch.params_size : 0;
			if (!p.params)
				return false;
		}
		if (!ctx->upload(p.params, launch.params, launch.params_size, launch.stream))
			return false;

		unsigned dims[3] = { 1, 1, 1 };
		for (unsigned d = 0; d < launch.work_dim && d < 3; ++d)
			dims[d] = (unsigned)launch.global_size[d];
		return ox_check(optixLaunch(p.pipeline, s, p.params, launch.params_size, &p.sbt,
		                            dims[0], dims[1], dims[2]), key.c_str());
	}

	void forget(const char* program) override
	{
		const std::string prefix = std::string(program) + "::";
		for (auto it = m_pipelines.begin(); it != m_pipelines.end(); ) {
			if (it->first.compare(0, prefix.size(), prefix) == 0) {
				destroy_pipeline(it->second);
				it = m_pipelines.erase(it);
			} else {
				++it;
			}
		}
	}
};

} /* anonymous namespace */

Backend* cuda_rt_backend(void* native)
{
	if (!native)
		return nullptr;
	OptixRt* backend = new OptixRt((cuda::Context*)native);
	if (!backend->initialize()) {
		delete backend;
		return nullptr;
	}
	return backend;
}

} } /* namespace husk::rt */
