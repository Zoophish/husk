/* Included ahead of the other headers in ISPC translations. */
#include "embree4/rtcore.isph"

/* What the handle of a top-level structure points to, see
   rt_native_compat.h. */
struct husk_rt_scene {
	RTCScene scene;
	const uniform uint32* user_ids;
};
