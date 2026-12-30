#include "rt_backend.h"
#include "../../husk_metal.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace husk { namespace rt {

namespace {

struct AccelRecord {
	id<MTLAccelerationStructure> accel;
	uint32_t generation;
};

static MTLIndirectAccelerationStructureInstanceDescriptor
instance_descriptor(const Instance& inst, id<MTLAccelerationStructure> blas)
{
	MTLIndirectAccelerationStructureInstanceDescriptor d;
	for (int c = 0; c < 4; ++c)
		d.transformationMatrix.columns[c] = MTLPackedFloat3Make(
			inst.transform[c * 3 + 0], inst.transform[c * 3 + 1], inst.transform[c * 3 + 2]);
	d.options = inst.opacity == Opacity::OPAQUE ? MTLAccelerationStructureInstanceOptionOpaque
	          : inst.opacity == Opacity::NON_OPAQUE ? MTLAccelerationStructureInstanceOptionNonOpaque
	          : MTLAccelerationStructureInstanceOptionNone;
	d.mask = inst.mask;
	d.intersectionFunctionTableOffset = 0;
	d.userID = inst.user_id;
	d.accelerationStructureID = blas.gpuResourceID;
	return d;
}

static MTLAccelerationStructureUsage usage(unsigned flags)
{
	return (flags & BUILD_FAST_TRACE ? MTLAccelerationStructureUsagePreferFastIntersection : 0)
	     | (flags & BUILD_FAST_BUILD ? MTLAccelerationStructureUsagePreferFastBuild : 0)
	     | (flags & BUILD_LOW_MEMORY ? MTLAccelerationStructureUsageMinimizeMemory : 0);
}

class MetalRt final : public Backend {
public:
	metal::Context* ctx;
	std::vector<AccelRecord> m_records;   /* id = slot + 1, generation above */
	std::vector<uint32_t> m_free_slots;

	explicit MetalRt(metal::Context* context) : ctx(context) {}

	~MetalRt() override
	{
		for (AccelRecord& r : m_records)
			if (r.accel)
				ctx->residency_remove(r.accel);
	}

	Accel store(id<MTLAccelerationStructure> accel)
	{
		uint32_t slot;
		if (!m_free_slots.empty()) {
			slot = m_free_slots.back();
			m_free_slots.pop_back();
			m_records[slot].accel = accel;
		} else {
			m_records.push_back(AccelRecord{ accel, 0 });
			slot = (uint32_t)m_records.size() - 1;
		}
		return { ((uint64_t)m_records[slot].generation << 32) | (uint64_t)(slot + 1) };
	}

	AccelRecord* resolve(Accel handle, const char* operation)
	{
		const uint32_t slot = (uint32_t)(handle.id & 0xffffffffu);
		const uint32_t generation = (uint32_t)(handle.id >> 32);
		if (slot == 0 || slot > m_records.size() ||
		    !m_records[slot - 1].accel || m_records[slot - 1].generation != generation) {
			log_error("%s: invalid acceleration structure handle %llu",
				operation, (unsigned long long)handle.id);
			return nullptr;
		}
		return &m_records[slot - 1];
	}

	Accel build(MTL4AccelerationStructureDescriptor* desc, Stream stream, const char* operation)
	{
		id<MTLDevice> device = ctx->device();
		const MTLAccelerationStructureSizes sizes =
			[device accelerationStructureSizesWithDescriptor:desc];
		id<MTLAccelerationStructure> accel =
			[device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
		if (!accel) {
			log_error("%s: allocation of %llu bytes failed", operation,
				(unsigned long long)sizes.accelerationStructureSize);
			return {};
		}
		id<MTLBuffer> scratch = nil;
		MTL4BufferRange scratch_range;
		if (sizes.buildScratchBufferSize > 0) {
			scratch = [device newBufferWithLength:sizes.buildScratchBufferSize
			                              options:MTLResourceStorageModePrivate];
			if (!scratch) {
				log_error("%s: scratch allocation of %llu bytes failed", operation,
					(unsigned long long)sizes.buildScratchBufferSize);
				return {};
			}
			scratch_range = MTL4BufferRange(scratch.gpuAddress, sizes.buildScratchBufferSize);
			ctx->residency_add(scratch);
		}
		ctx->residency_add(accel);

		const bool ok = ctx->encode(stream, ^(id<MTL4ComputeCommandEncoder> encoder) {
			[encoder buildAccelerationStructure:accel descriptor:desc scratchBuffer:scratch_range];
		});
		if (scratch)
			ctx->retire(stream, scratch);
		if (!ok) {
			ctx->residency_remove(accel);
			return {};
		}
		return store(accel);
	}

	Accel build_blas(const Geometry* geometry, int count, Stream stream, unsigned flags) override
	{
		@autoreleasepool {
		NSMutableArray<MTL4AccelerationStructureGeometryDescriptor*>* geometries =
			[NSMutableArray new];
		for (int i = 0; i < count; ++i) {
			const Geometry& g = geometry[i];
			id<MTLBuffer> data = ctx->buffer(g.data);
			if (!data) {
				log_error("rt::build_blas: geometry %d has no data buffer", i);
				return {};
			}
			const MTLGPUAddress data_address = data.gpuAddress + g.data_offset;
			if (g.kind == GeometryKind::TRIANGLES) {
				MTL4AccelerationStructureTriangleGeometryDescriptor* t =
					[MTL4AccelerationStructureTriangleGeometryDescriptor new];
				t.vertexBuffer = MTL4BufferRange(data_address);
				t.vertexFormat = MTLAttributeFormatFloat3;
				t.vertexStride = g.stride ? g.stride : 12;
				t.triangleCount = g.count;
				if (g.indices) {
					id<MTLBuffer> indices = ctx->buffer(g.indices);
					if (!indices) {
						log_error("rt::build_blas: geometry %d has an invalid index buffer", i);
						return {};
					}
					t.indexBuffer = MTL4BufferRange(indices.gpuAddress + g.index_offset);
					t.indexType = MTLIndexTypeUInt32;
				}
				t.opaque = g.opaque;
				[geometries addObject:t];
			} else {
				MTL4AccelerationStructureBoundingBoxGeometryDescriptor* b =
					[MTL4AccelerationStructureBoundingBoxGeometryDescriptor new];
				b.boundingBoxBuffer = MTL4BufferRange(data_address);
				b.boundingBoxStride = g.stride ? g.stride : 24;
				b.boundingBoxCount = g.count;
				b.opaque = g.opaque;
				[geometries addObject:b];
			}
		}
		MTL4PrimitiveAccelerationStructureDescriptor* desc =
			[MTL4PrimitiveAccelerationStructureDescriptor new];
		desc.geometryDescriptors = geometries;
		desc.usage = usage(flags);
		return build(desc, stream, "rt::build_blas");
		}
	}

	Accel build_tlas(const Instance* instances, int count,
	                 const Accel* blas, int blas_count, Stream stream, unsigned flags) override
	{
		@autoreleasepool {
		std::vector<id<MTLAccelerationStructure>> structures((size_t)blas_count);
		for (int i = 0; i < blas_count; ++i) {
			AccelRecord* record = resolve(blas[i], "rt::build_tlas");
			if (!record) return {};
			structures[(size_t)i] = record->accel;
		}
		std::vector<MTLIndirectAccelerationStructureInstanceDescriptor> records((size_t)count);
		for (int i = 0; i < count; ++i) {
			if (instances[i].blas >= (unsigned)blas_count) {
				log_error("rt::build_tlas: instance %d names structure %u of %d",
					i, instances[i].blas, blas_count);
				return {};
			}
			records[(size_t)i] = instance_descriptor(instances[i], structures[instances[i].blas]);
		}
		const size_t bytes = records.size() * sizeof(records[0]);
		id<MTLBuffer> instance_buffer = [ctx->device() newBufferWithBytes:records.data()
			length:bytes options:MTLResourceStorageModeShared];
		if (!instance_buffer) {
			log_error("rt::build_tlas: instance buffer allocation failed");
			return {};
		}
		ctx->residency_add(instance_buffer);

		MTL4InstanceAccelerationStructureDescriptor* desc =
			[MTL4InstanceAccelerationStructureDescriptor new];
		desc.instanceDescriptorBuffer = MTL4BufferRange(instance_buffer.gpuAddress, bytes);
		desc.instanceDescriptorStride = sizeof(records[0]);
		desc.instanceCount = (NSUInteger)count;
		desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
		desc.usage = usage(flags);
		const Accel result = build(desc, stream, "rt::build_tlas");
		ctx->retire(stream, instance_buffer);
		return result;
		}
	}

	bool compact(Accel* accels, int count, Stream stream) override
	{
		@autoreleasepool {
		id<MTLBuffer> sizes = [ctx->device() newBufferWithLength:(NSUInteger)count * 8
			options:MTLResourceStorageModeShared];
		std::vector<id<MTLAccelerationStructure>> structures((size_t)count);
		for (int i = 0; i < count; ++i) {
			AccelRecord* record = resolve(accels[i], "rt::compact");
			if (!record) return false;
			structures[(size_t)i] = record->accel;
		}
		if (!sizes) {
			log_error("rt::compact: buffer allocation failed");
			return false;
		}
		ctx->residency_add(sizes);
		bool ok = ctx->encode(stream, ^(id<MTL4ComputeCommandEncoder> encoder) {
			for (size_t i = 0; i < structures.size(); ++i)
				[encoder writeCompactedAccelerationStructureSize:structures[i]
					toBuffer:MTL4BufferRange(sizes.gpuAddress + i * 8, 8)];
		});
		if (ok)
			ctx->finish_stream(stream);
		const uint64_t* bytes = (const uint64_t*)sizes.contents;
		for (int i = 0; ok && i < count; ++i) {
			id<MTLAccelerationStructure> from = structures[(size_t)i];
			id<MTLAccelerationStructure> to =
				[ctx->device() newAccelerationStructureWithSize:bytes[i]];
			if (!to) {
				log_error("rt::compact: allocation of %llu bytes failed", (unsigned long long)bytes[i]);
				ok = false;
				break;
			}
			ctx->residency_add(to);
			ok = ctx->encode(stream, ^(id<MTL4ComputeCommandEncoder> encoder) {
				[encoder copyAndCompactAccelerationStructure:from toAccelerationStructure:to];
			});
			if (!ok) {
				ctx->residency_remove(to);
				break;
			}
			forget(accels[i]);
			ctx->retire(stream, from);
			accels[i] = store(to);
		}
		ctx->retire(stream, sizes);
		return ok;
		}
	}

	bool inline_queries() override { return true; }

	uint64_t handle(Accel accel) override
	{
		AccelRecord* record = resolve(accel, "rt::handle");
		return record ? record->accel.gpuResourceID._impl : 0;
	}

	void release(Accel accel) override
	{
		AccelRecord* record = resolve(accel, "rt::release");
		if (!record) return;
		ctx->retire({}, record->accel);
		forget(accel);
	}

	/* Invalidates a handle that resolves. */
	void forget(Accel accel)
	{
		AccelRecord& record = m_records[(size_t)(accel.id & 0xffffffffu) - 1];
		record.accel = nil;
		record.generation++;
		m_free_slots.push_back((uint32_t)(accel.id & 0xffffffffu) - 1);
	}
};

} /* anonymous namespace */

/* Shader validation breaks top-level builds on Metal 4 queues (macOS
   26.2). It copies the instance descriptors to buffers that are not
   resident, so the build reads zeros and every ray misses. */
static bool shader_validation_on()
{
	const char* value = getenv("MTL_SHADER_VALIDATION");
	return value && value[0] && strcmp(value, "0") != 0;
}

Backend* metal_rt_backend(void* native)
{
	if (!native)
		return nullptr;
	if (shader_validation_on()) {
		static std::once_flag once;
		std::call_once(once, [] {
			log_error("rt: Metal's shader validation breaks acceleration structures, so ray "
				"tracing is disabled; set MTL_SHADER_VALIDATION=0 to use the rest of HUSK_VALIDATE");
		});
		return nullptr;
	}
	return new MetalRt((metal::Context*)native);
}

} } /* namespace husk::rt */
