#include "rt_backend.h"
#include "../husk_metal.h"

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

	Accel build_blas(const Geometry* geometry, int count, Stream stream) override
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
		return build(desc, stream, "rt::build_blas");
		}
	}

	Accel build_tlas(const Instance* instances, int count,
	                 const Accel* blas, int blas_count, Stream stream) override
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
		const Accel result = build(desc, stream, "rt::build_tlas");
		ctx->retire(stream, instance_buffer);
		return result;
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
		record->accel = nil;
		record->generation++;
		m_free_slots.push_back((uint32_t)(accel.id & 0xffffffffu) - 1);
	}
};

} /* anonymous namespace */

Backend* metal_rt_backend(void* native)
{
	if (!native)
		return nullptr;
	return new MetalRt((metal::Context*)native);
}

} } /* namespace husk::rt */
