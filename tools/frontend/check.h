#pragma once
/* Rules of the kernel language that Clang does not enforce. */

#include "clang.h"
#include "diagnostics.h"
#include "program.h"

#include <string>
#include <string_view>

namespace husk { namespace frontend {

/* Returns true for swizzles of two or more components that
   compat/vector_compat.h supports. Struct fields cannot use these names, so a
   match is always a swizzle. */
bool is_swizzle(std::string_view name);

/* Returns true for get_global_id, get_local_id, get_group_id and
   get_local_size. */
bool is_work_item_query(std::string_view name);

/* Returns true for __global, __constant, __local and __private. */
bool is_address_space(std::string_view token);

/* Returns the annotation that a macro in builtins.h attached to a
   declaration, e.g. "husk.kernel". Empty if there is none. */
std::string annotation_of(CXCursor declaration);

/* Reports every violation in the source. */
void check_rules(Source& source, Diagnostics& diagnostics);

} } /* namespace husk::frontend */
