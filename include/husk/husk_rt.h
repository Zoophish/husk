#ifndef HUSK_RT_H
#define HUSK_RT_H

/* Ray tracing acceleration structures (HUSK_EXT_RT). A kernel reaches
   a structure through its handle, written into an ordinary buffer. */

#include "husk.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint64_t id; } husk_rt_accel;

typedef enum {
	HUSK_RT_TRIANGLES,
	HUSK_RT_AABBS
} husk_rt_geometry_kind;

/* Positions are three floats, boxes six (min then max); stride 0 is
   packed. Without indices, triangles take consecutive positions. */
typedef struct husk_rt_geometry {
	husk_rt_geometry_kind kind;
	husk_buffer data;
	size_t data_offset;
	size_t stride;
	husk_buffer indices;        /* packed uint32 triples; triangles only; zero id = none */
	size_t index_offset;
	unsigned vertices;          /* positions the indices address */
	unsigned count;             /* triangles or boxes */
	bool opaque;                /* candidates need no filtering in the kernel */
} husk_rt_geometry;

/* Whether traversal commits an instance's hits itself or hands each
   candidate to the kernel; FROM_GEOMETRY takes the geometry's flag. */
typedef enum {
	HUSK_OPACITY_FROM_GEOMETRY,
	HUSK_OPACITY_OPAQUE,
	HUSK_OPACITY_NON_OPAQUE
} husk_rt_opacity;

typedef struct husk_rt_instance {
	float transform[12];        /* 3x4 affine, column-major */
	unsigned blas;              /* index into husk_rt_build_tlas's list */
	unsigned mask;
	unsigned user_id;
	husk_rt_opacity opacity;
} husk_rt_instance;

/* Preferences for a build, combined with |. A backend ignores the ones
   it has no equivalent for. */
enum {
	HUSK_RT_BUILD_DEFAULT          = 0,
	HUSK_RT_BUILD_FAST_TRACE       = 1 << 0,
	HUSK_RT_BUILD_FAST_BUILD       = 1 << 1,
	HUSK_RT_BUILD_LOW_MEMORY       = 1 << 2,
	HUSK_RT_BUILD_ALLOW_COMPACTION = 1 << 3   /* required by husk_rt_compact */
};

bool husk_rt_available(husk_device* device);

/* Builds queue on the stream like dispatches. */
husk_rt_accel husk_rt_build_blas(husk_device* device, const husk_rt_geometry* geometry,
                              int count, husk_stream stream, unsigned flags);
husk_rt_accel husk_rt_build_tlas(husk_device* device, const husk_rt_instance* instances,
                              int count, const husk_rt_accel* blas, int blas_count,
                              husk_stream stream, unsigned flags);

/* Moves structures built with HUSK_RT_BUILD_ALLOW_COMPACTION into
   allocations of the smallest possible size, and replaces the handles
   in accels. Compact bottom-level structures before a top-level
   structure uses them. Waits once for the stream, so pass many
   structures per call. Returns false if any structure could not be
   compacted; its handle then remains valid. */
bool husk_rt_compact(husk_device* device, husk_rt_accel* accels, int count, husk_stream stream);

uint64_t husk_rt_handle(husk_device* device, husk_rt_accel accel);

/* Releases an acceleration structure. husk frees the memory after all
   submitted work, and all top-level structures that reference it, have
   completed. */
void husk_rt_release(husk_device* device, husk_rt_accel accel);

#ifdef __cplusplus
}
#endif

#endif /* HUSK_RT_H */
