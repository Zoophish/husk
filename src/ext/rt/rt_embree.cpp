/* Embree acceleration structures for the native and ISPC backends. The handle that
   kernels receive points to a husk_rt_scene (rt_native_compat.h). */

#include "rt_backend.h"
#include "../../husk_native.h"

#include "rt_native_compat.h"

#include <cstring>
#include <memory>

namespace husk { namespace rt {

namespace {

struct AccelRecord {
	RTCScene scene = nullptr;
	std::vector<uint32_t> user_ids;          /* of the instances, if top-level */
	std::unique_ptr<husk_rt_scene> handle;   /* if top-level */
	uint32_t generation = 0;
};

void embree_error(void*, RTCError, const char* message)
{
	log_error("embree: %s", message);
}

class EmbreeRt final : public Backend {
public:
	explicit EmbreeRt(native::Context* context) : ctx(context) {}

	~EmbreeRt() override
	{
		for (AccelRecord& record : m_records)
			if (record.scene)
				rtcReleaseScene(record.scene);
		if (m_device)
			rtcReleaseDevice(m_device);
	}

	bool init()
	{
		m_device = rtcNewDevice(nullptr);
		if (!m_device) {
			log_error("rt: rtcNewDevice failed (%d)", (int)rtcGetDeviceError(nullptr));
			return false;
		}
		rtcSetDeviceErrorFunction(m_device, embree_error, nullptr);
		if (!rtcGetDeviceProperty(m_device, RTC_DEVICE_PROPERTY_RAY_MASK_SUPPORTED)) {
			log_error("rt: this build of Embree does not support ray masks");
			return false;
		}
		return true;
	}

	Accel build_blas(const Geometry* geometry, int count, Stream, unsigned flags) override
	{
		AccelRecord record;
		record.scene = rtcNewScene(m_device);
		bool ok = record.scene != nullptr;
		for (int i = 0; ok && i < count; ++i)
			ok = add_triangles(geometry[i], (unsigned)i, record.scene);
		return finish(std::move(record), ok, flags);
	}

	Accel build_tlas(const Instance* instances, int count,
	                 const Accel* blas, int blas_count, Stream, unsigned flags) override
	{
		AccelRecord record;
		record.scene = rtcNewScene(m_device);
		record.handle.reset(new husk_rt_scene());
		bool ok = record.scene != nullptr;
		for (int i = 0; ok && i < count; ++i) {
			const Instance& in = instances[i];
			if (in.blas >= (unsigned)blas_count) {
				log_error("rt::build_tlas: instance %d uses structure %u, but there are %d",
					i, in.blas, blas_count);
				ok = false;
				break;
			}
			const AccelRecord* bottom = resolve(blas[in.blas], "rt::build_tlas");
			if (!bottom || bottom->handle) {
				if (bottom)
					log_error("rt::build_tlas: structure %u is itself top-level", in.blas);
				ok = false;
				break;
			}
			RTCGeometry g = rtcNewGeometry(m_device, RTC_GEOMETRY_TYPE_INSTANCE);
			rtcSetGeometryInstancedScene(g, bottom->scene);
			rtcSetGeometryTransform(g, 0, RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR, in.transform);
			rtcSetGeometryMask(g, in.mask);
			record.user_ids.push_back(in.user_id);
			attach(g, (unsigned)i, record.scene);
		}
		return finish(std::move(record), ok, flags);
	}

	/* Embree allocates structures at their final size. */
	bool compact(Accel*, int, Stream) override { return true; }

	bool inline_queries() override { return true; }

	uint64_t handle(Accel accel) override
	{
		const AccelRecord* record = resolve(accel, "rt::handle");
		if (!record)
			return 0;
		if (!record->handle) {
			log_error("rt::handle: kernels trace top-level structures only");
			return 0;
		}
		return (uint64_t)(uintptr_t)record->handle.get();
	}

	void release(Accel accel) override
	{
		AccelRecord* record = resolve(accel, "rt::release");
		if (!record)
			return;
		rtcReleaseScene(record->scene);
		record->scene = nullptr;
		record->handle.reset();
		record->generation++;
		m_free_slots.push_back((uint32_t)accel.id - 1);
	}

private:
	native::Context* ctx;
	RTCDevice m_device = nullptr;
	std::vector<AccelRecord> m_records;   /* id: slot + 1 in the low half, generation above */
	std::vector<uint32_t> m_free_slots;

	static void attach(RTCGeometry geometry, unsigned id, RTCScene scene)
	{
		rtcCommitGeometry(geometry);
		rtcAttachGeometryByID(scene, geometry, id);
		rtcReleaseGeometry(geometry);
	}

	/* Embree copies the input, so callers may release their buffers. */
	bool add_triangles(const Geometry& g, unsigned id, RTCScene scene)
	{
		static const char* OPERATION = "rt::build_blas";
		if (g.kind != GeometryKind::TRIANGLES) {
			log_error("%s: geometry %u: the Embree backend only supports triangles", OPERATION, id);
			return false;
		}
		if (g.count == 0)
			return true;
		const size_t vertices = g.indices ? g.vertices : 3 * (size_t)g.count;
		if (vertices == 0) {
			log_error("%s: geometry %u has indices but no vertex count", OPERATION, id);
			return false;
		}
		const size_t stride = g.stride ? g.stride : 12;
		const unsigned char* from =
			ctx->bytes(g.data, g.data_offset, (vertices - 1) * stride + 12, OPERATION);
		const unsigned char* indices = !g.indices ? nullptr :
			ctx->bytes(g.indices, g.index_offset, 12 * (size_t)g.count, OPERATION);
		if (!from || (g.indices && !indices))
			return false;

		RTCGeometry geometry = rtcNewGeometry(m_device, RTC_GEOMETRY_TYPE_TRIANGLE);
		float* positions = (float*)rtcSetNewGeometryBuffer(geometry, RTC_BUFFER_TYPE_VERTEX, 0,
			RTC_FORMAT_FLOAT3, 12, vertices);
		uint32_t* triangles = (uint32_t*)rtcSetNewGeometryBuffer(geometry, RTC_BUFFER_TYPE_INDEX, 0,
			RTC_FORMAT_UINT3, 12, g.count);
		if (!positions || !triangles) {
			rtcReleaseGeometry(geometry);
			return false;
		}
		for (size_t i = 0; i < vertices; ++i)
			memcpy(positions + 3 * i, from + i * stride, 12);
		if (indices)
			memcpy(triangles, indices, 12 * (size_t)g.count);
		for (size_t i = 0; i < 3 * (size_t)g.count; ++i) {
			if (!indices)
				triangles[i] = (uint32_t)i;
			if (triangles[i] >= vertices) {
				log_error("%s: triangle %zu of geometry %u uses vertex %u, but there are %zu",
					OPERATION, i / 3, id, triangles[i], vertices);
				rtcReleaseGeometry(geometry);
				return false;
			}
		}
		rtcSetGeometryMask(geometry, 0xffffffffu);
		attach(geometry, id, scene);
		return true;
	}

	Accel finish(AccelRecord&& record, bool ok, unsigned flags)
	{
		if (ok) {
			/* no gaps between adjacent triangles */
			rtcSetSceneFlags(record.scene, (RTCSceneFlags)(RTC_SCENE_FLAG_ROBUST |
				(flags & BUILD_LOW_MEMORY ? RTC_SCENE_FLAG_COMPACT : 0)));
			rtcSetSceneBuildQuality(record.scene, flags & BUILD_FAST_BUILD ? RTC_BUILD_QUALITY_LOW
				: flags & BUILD_FAST_TRACE ? RTC_BUILD_QUALITY_HIGH : RTC_BUILD_QUALITY_MEDIUM);
			rtcCommitScene(record.scene);
			ok = rtcGetDeviceError(m_device) == RTC_ERROR_NONE;
		}
		if (!ok) {
			if (record.scene)
				rtcReleaseScene(record.scene);
			return {};
		}
		uint32_t slot;
		if (!m_free_slots.empty()) {
			slot = m_free_slots.back();
			m_free_slots.pop_back();
		} else {
			slot = (uint32_t)m_records.size();
			m_records.emplace_back();
		}
		if (record.handle)
			*record.handle = { record.scene, record.user_ids.data() };
		record.generation = m_records[slot].generation;
		m_records[slot] = std::move(record);
		return { (uint64_t)m_records[slot].generation << 32 | (uint64_t)(slot + 1) };
	}

	AccelRecord* resolve(Accel accel, const char* operation)
	{
		const uint32_t slot = (uint32_t)accel.id - 1;
		if (slot < m_records.size() && m_records[slot].scene &&
		    m_records[slot].generation == (uint32_t)(accel.id >> 32))
			return &m_records[slot];
		log_error("%s: invalid acceleration structure handle %llu",
			operation, (unsigned long long)accel.id);
		return nullptr;
	}
};

} /* anonymous namespace */

Backend* embree_rt_backend(void* native)
{
	EmbreeRt* backend = new EmbreeRt((native::Context*)native);
	if (backend->init())
		return backend;
	delete backend;
	return nullptr;
}

} } /* namespace husk::rt */
