/* Included ahead of the other headers in native translations, outside
   the namespace of the program. */
#ifndef HUSK_RT_NATIVE_COMPAT
#define HUSK_RT_NATIVE_COMPAT
#include <embree4/rtcore.h>

/* What the handle of a top-level structure points to. */
struct husk_rt_scene {
	RTCScene scene;
	const unsigned* user_ids;   /* Instance::user_id by instance */
};

#endif /* HUSK_RT_NATIVE_COMPAT */
