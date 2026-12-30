#pragma once
/* Translates a program by applying edits to its original text. Each
   target supplies the edits and any code to append. assemble() applies
   them. */

#include "program.h"

#include <string>
#include <vector>

namespace husk { namespace frontend {

struct EmitOptions {
	std::string program;     /* the program's name */
	bool profile = false;    /* add the zone counter buffer to entries */
	bool fast_math = false;  /* allow the target to reorder and approximate floating point */
};

/* Replaces a span of a file. An empty span inserts. */
struct Edit {
	Span at;
	std::string text;
};

struct Translation {
	std::vector<Edit> edits;
	std::vector<Edit> errors;   /* what the target does not support, and where */
	std::string epilogue;    /* code appended to the source */
	std::string table;       /* C++ for the application, if the source is not C++ */
};

struct Target {
	const char* name;                    /* value of --lang */
	/* headers in tools/, in order; they may only define names in
	   builtins.h */
	std::vector<std::string> compat;
	std::vector<std::string> features;   /* macros defined as 1 */
	const char* fast_math;               /* code that enables fast math; empty if the runtime compiler has an option for it */
	Translation (*emit)(const Program& program, const EmitOptions& options);
	/* Checks the assembled source for features the target lacks and
	   reports them. builtins is the path of builtins.h. May be null. */
	bool (*check)(const std::string& source, const std::string& builtins);
};

/* Returns null for an unknown name. */
const Target* find_target(const std::string& name);

Translation emit_opencl(const Program& program, const EmitOptions& options);
bool check_opencl(const std::string& source, const std::string& builtins);
Translation emit_msl(const Program& program, const EmitOptions& options);
Translation emit_cuda(const Program& program, const EmitOptions& options);
Translation emit_ispc(const Program& program, const EmitOptions& options);
Translation emit_native(const Program& program, const EmitOptions& options);

/* Macros that start every translation: features and zone counting. */
std::string preface(const Target& target, const EmitOptions& options);

/* Returns the source with its includes expanded and the edits applied.
   #line directives map the result to the original files. */
std::string assemble(const Program& program, const Translation& translation);

/* Returns the parameter list of an entry, followed by the zone counters
   in profiling builds and by extra if it is not empty. */
std::string parameter_list(const Entry& entry, const EmitOptions& options,
                           const std::string& extra = "");

/* Replaces the __kernel keyword of each entry. */
void rewrite_keywords(const Program& program, const std::string& kernel, Translation& translation);

/* Rewrites calls to the named work-item queries, e.g. get_global_id(d)
   to __item.get_global_id(d). */
void rewrite_queries(const Program& program, const std::vector<std::string>& names,
                     Translation& translation);

/* Adds the target's storage qualifier to __local variables. Pointers to
   them do not take it. */
void declare_local_variables(const Program& program, const std::string& storage,
                             Translation& translation);

/* Rewrites swizzles as the accessors in compat/vector_compat.h: v.xy becomes
   v._xy() when read and v._set_xy() when assigned. */
void rewrite_swizzles(const Program& program, Translation& translation);

/* Returns static assertions that shared structs have the layout that
   Clang computed. */
std::string layout_assertions(const Program& program);

/* Returns the kernels' argument lists as a comment, which ends each
   translation. read_kernel_args() in src/husk_api.cpp parses it. */
std::string kernel_args(const Program& program);

} } /* namespace husk::frontend */
