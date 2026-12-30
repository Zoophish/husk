#pragma once
/* Ray tracing acceleration structures (HUSK_EXT_RT). A kernel reaches
   a structure through its handle, written into an ordinary buffer. */

#include "husk/husk.hpp"

namespace husk { namespace rt {

struct Accel {
	uint64_t id = 0;
	explicit operator bool() const { return id != 0; }
	bool operator==(Accel other) const { return id == other.id; }
	bool operator!=(Accel other) const { return id != other.id; }
};

enum class GeometryKind { TRIANGLES, AABBS };

/* Positions are three floats, boxes six (min then max); stride 0 is
   packed. Without indices, triangles take consecutive positions. */
struct Geometry {
	GeometryKind kind = GeometryKind::TRIANGLES;
	Buffer   data = {};
	size_t   data_offset = 0;
	size_t   stride = 0;
	Buffer   indices = {};      /* packed uint32 triples; TRIANGLES only */
	size_t   index_offset = 0;
	unsigned vertices = 0;      /* positions the indices address */
	unsigned count = 0;         /* triangles or boxes */
	bool     opaque = true;     /* candidates need no filtering in the kernel */
};

/* Whether traversal commits an instance's hits itself or hands each
   candidate to the kernel; FROM_GEOMETRY takes the geometry's flag. */
enum class Opacity { FROM_GEOMETRY, OPAQUE, NON_OPAQUE };

struct Instance {
	float    transform[12] = { 1, 0, 0,  0, 1, 0,  0, 0, 1,  0, 0, 0 };  /* 3x4 affine, column-major */
	unsigned blas = 0;          /* index into build_tlas's list */
	unsigned mask = 0xffu;
	unsigned user_id = 0;
	Opacity  opacity = Opacity::FROM_GEOMETRY;
};

/* Preferences for a build, combined with |. A backend ignores the ones
   it has no equivalent for. */
enum BuildFlags : unsigned {
	BUILD_DEFAULT          = 0,
	BUILD_FAST_TRACE       = 1 << 0,
	BUILD_FAST_BUILD       = 1 << 1,
	BUILD_LOW_MEMORY       = 1 << 2,
	BUILD_ALLOW_COMPACTION = 1 << 3   /* required by compact() */
};

bool available(Device& device);

/* Whether every kernel may trace, or only __kernel_rt entries. */
bool inline_queries(Device& device);

/* Builds queue on the stream like dispatches. */
Accel build_blas(Device& device, const Geometry* geometry, int count, Stream stream = {},
                 unsigned flags = BUILD_DEFAULT);
Accel build_tlas(Device& device, const Instance* instances, int count,
                 const Accel* blas, int blas_count, Stream stream = {},
                 unsigned flags = BUILD_DEFAULT);

/* Moves structures built with BUILD_ALLOW_COMPACTION into allocations
   of the smallest possible size, and replaces the handles in accels.
   Compact bottom-level structures before a top-level structure uses
   them. Waits once for the stream, so pass many structures per call.
   Returns false if any structure could not be compacted; its handle
   then remains valid. */
bool compact(Device& device, Accel* accels, int count, Stream stream = {});

uint64_t handle(Device& device, Accel accel);

/* Releases an acceleration structure. husk frees the memory after all
   submitted work, and all top-level structures that reference it, have
   completed. */
void release(Device& device, Accel accel);

} } /* namespace husk::rt */
