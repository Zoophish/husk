#ifndef HUSK_RT_H
#define HUSK_RT_H

/* Ray tracing acceleration structures (HUSK_EXT_RT). A kernel reaches
   a structure through its handle, written into an ordinary buffer. */

#include "husk.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint64_t id; } husk_accel;

typedef enum {
	HUSK_GEOMETRY_TRIANGLES,
	HUSK_GEOMETRY_AABBS
} husk_geometry_kind;

/* Positions are three floats, boxes six (min then max); stride 0 is
   packed. Without indices, triangles take consecutive positions. */
typedef struct husk_geometry {
	husk_geometry_kind kind;
	husk_buffer data;
	size_t data_offset;
	size_t stride;
	husk_buffer indices;        /* packed uint32 triples; triangles only; zero id = none */
	size_t index_offset;
	unsigned count;             /* triangles or boxes */
	bool opaque;                /* candidates need no filtering in the kernel */
} husk_geometry;

typedef struct husk_instance {
	float transform[12];        /* 3x4 affine, column-major */
	unsigned blas;              /* index into husk_rt_build_tlas's list */
	unsigned mask;
	unsigned user_id;
} husk_instance;

bool husk_rt_available(husk_device* device);

/* Builds queue on the stream like dispatches. */
husk_accel husk_rt_build_blas(husk_device* device, const husk_geometry* geometry,
                              int count, husk_stream stream);
husk_accel husk_rt_build_tlas(husk_device* device, const husk_instance* instances,
                              int count, const husk_accel* blas, int blas_count,
                              husk_stream stream);

uint64_t husk_rt_handle(husk_device* device, husk_accel accel);

void husk_rt_release(husk_device* device, husk_accel accel);

#ifdef __cplusplus
}
#endif

#endif /* HUSK_RT_H */
