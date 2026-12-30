#ifndef __husk_native_abi
#define __husk_native_abi
/* Interface between native kernels and the native backend. Each translation
   contains a copy, so this file must not include other husk headers. */

#include <cstdint>

namespace husk {

namespace native {

/* The current work item. */
struct Item {
	uint32_t global_id[3];
	uint32_t local_id[3];
	uint32_t group_id[3];
	uint32_t local_size[3];
	/* blocks until every item of the group reaches a barrier */
	void (*barrier)(Item* item);
};

/* args holds one pointer per argument, in declaration order. It points
   to the buffer pointer or to the value. */
struct Entry {
	const char* name;
	/* Runs count items, starting at item and consecutive in dimension 0.
	   They must belong to one group. */
	void (*run)(Item* item, uint32_t count, const void* const* args);
	bool has_barriers;   /* count must be 1 */
};

} /* namespace native */

/* One translated program, exported as husk_native_program_<name>. */
struct NativeProgram {
	const native::Entry* entries;   /* ends with a null name */
	const char* kernel_args;
};

} /* namespace husk */

#endif /* __husk_native_abi */
