#pragma once
/* The shared kernel dialect.

   Kernel sources are written once, in OpenCL C syntax, under three
   conventions:

     - Every pointer carries an explicit address-space qualifier
       (__private T*, never bare T*).
     - Vector literals are constructor-style: float4(a, b, c).
     - __kernel parameter lists are written out literally (no macros) since
       the signature rewrite below cannot see through them.

   With those held, the whole dialect maps through the preprocessor:
   Metal reads constructor literals natively and the prelude below
   carries the qualifiers and work-item functions; OpenCL maps the
   literals back with macros in the backend (CL_PRELUDE in
   husk_opencl.cpp) — one per constructor type the kernels use. dialect_to_msl rewrites __kernel entry signatures
   only, and is frozen at that scope: thread-position arguments are
   appended, and by-value parameters pack into one generated struct —
   Metal gives a kernel 31 buffer bindings and every loose by-value
   argument would occupy one. The struct unpacks into locals at
   function entry, so bodies compile unchanged, and carries the global
   work offset in a trailing __gwo member; the Metal backend packs
   staged arguments and the dispatch offset to the same layout.

   A construct outside the dialect fails at Metal compile time with the
   translated source in the log — except C-style vector literals, which
   Metal accepts with different semantics; dialect_check rejects those
   at build time. */

#include <cctype>
#include <string>
#include <vector>

/* get_global_id is only valid inside entry points; helpers must take
   the index as a parameter. It reads the packed-struct __gwo member so
   sliced dispatches see their global work offset, as on OpenCL. */
static const char* MSL_PRELUDE = R"(
#include <metal_stdlib>
using namespace metal;
#define __OPENCL_VERSION__ 120
#define __kernel kernel
#define __global device
#define __constant constant
#define __local threadgroup
#define __private thread
#define get_global_id(d) (__gid[d] + __params.__gwo[d])
#define get_local_id(d) __lid[d]
#define get_group_id(d) __wgid[d]
#define get_local_size(d) __tpg[d]
#define CLK_LOCAL_MEM_FENCE mem_flags::mem_threadgroup
#define CLK_GLOBAL_MEM_FENCE mem_flags::mem_device
#define barrier threadgroup_barrier
inline uint atomic_inc(volatile threadgroup uint* p)
{ return atomic_fetch_add_explicit((volatile threadgroup atomic_uint*)p, 1u, memory_order_relaxed); }
inline uint atomic_inc(volatile device uint* p)
{ return atomic_fetch_add_explicit((volatile device atomic_uint*)p, 1u, memory_order_relaxed); }
inline int atomic_inc(volatile threadgroup int* p)
{ return atomic_fetch_add_explicit((volatile threadgroup atomic_int*)p, 1, memory_order_relaxed); }
inline int atomic_inc(volatile device int* p)
{ return atomic_fetch_add_explicit((volatile device atomic_int*)p, 1, memory_order_relaxed); }
inline uint atomic_add(volatile threadgroup uint* p, uint v)
{ return atomic_fetch_add_explicit((volatile threadgroup atomic_uint*)p, v, memory_order_relaxed); }
inline uint atomic_add(volatile device uint* p, uint v)
{ return atomic_fetch_add_explicit((volatile device atomic_uint*)p, v, memory_order_relaxed); }
inline int atomic_add(volatile device int* p, int v)
{ return atomic_fetch_add_explicit((volatile device atomic_int*)p, v, memory_order_relaxed); }
inline uint atomic_or(volatile device uint* p, uint v)
{ return atomic_fetch_or_explicit((volatile device atomic_uint*)p, v, memory_order_relaxed); }
inline uint atomic_or(volatile threadgroup uint* p, uint v)
{ return atomic_fetch_or_explicit((volatile threadgroup atomic_uint*)p, v, memory_order_relaxed); }
inline float vload_half(size_t i, const device half* p) { return (float)p[i]; }
inline void vstore_half(float v, size_t i, device half* p) { p[i] = (half)v; }
inline float as_float(uint x) { return as_type<float>(x); }
inline float as_float(int x) { return as_type<float>(x); }
inline uint as_uint(float x) { return as_type<uint>(x); }
inline int as_int(float x) { return as_type<int>(x); }
#ifndef HUSK_PROF
#define HUSK_PROF 0
#define HUSK_PROF_ADD(zone, count)
#endif
#line 1
)";

/* HUSK_PROFILE builds prepend this ahead of the prelude: entries gain
   an injected __husk_prof parameter and the counting macro is live. */
static const char* PROF_PRELUDE =
	"#define HUSK_PROF 1\n"
	"#define HUSK_PROF_ADD(zone, count) atomic_add(&__husk_prof[(zone)], (uint)(count))\n";

/* Append the zone-counter parameter to every entry signature
   (prototypes included, so declarations stay consistent). */
inline std::string dialect_inject_prof(const std::string& source)
{
	std::string out = source;
	size_t pos = 0;
	while ((pos = out.find("__kernel", pos)) != std::string::npos) {
		const size_t open = out.find('(', pos);
		if (open == std::string::npos)
			break;
		size_t close = open + 1;
		for (int depth = 1; close < out.size() && depth > 0; ++close) {
			if (out[close] == '(') depth++;
			if (out[close] == ')') depth--;
		}
		close--;  /* at the closing ')' */
		const size_t body = out.find_first_not_of(" \t\n", open + 1);
		const bool empty = body != std::string::npos && out[body] == ')';
		const std::string param =
			std::string(empty ? "" : ", ") + "__global uint *__husk_prof";
		out.insert(close, param);
		pos = close + param.size() + 1;
	}
	return out;
}

/* C-style vector literals are the one dialect violation Metal accepts
   with the wrong meaning instead of rejecting: (float2)(x, y) parses
   in MSL as a comma-expression cast and broadcasts the last element.
   Catch them before translation. */
inline bool dialect_check(const std::string& source, std::string& error)
{
	/* blank comments in place, preserving line numbers */
	std::string s = source;
	for (size_t i = 0; i + 1 < s.size(); ++i) {
		if (s[i] == '/' && (s[i + 1] == '*' || s[i + 1] == '/')) {
			const bool block = s[i + 1] == '*';
			size_t end = block ? s.find("*/", i + 2) : s.find('\n', i + 2);
			if (end == std::string::npos) end = s.size();
			else if (block) end += 2;
			for (size_t j = i; j < end; ++j)
				if (s[j] != '\n') s[j] = ' ';
			i = end - 1;
		}
	}
	static const char* bases[] = { "float", "int", "uint", "half", "char",
		"uchar", "short", "ushort", "long", "ulong", "double" };
	static const char* widths[] = { "2", "3", "4", "8", "16" };
	size_t line = 1;
	for (size_t i = 0; i < s.size(); ++i) {
		if (s[i] == '\n') { line++; continue; }
		if (s[i] != '(') continue;
		for (const char* base : bases)
		for (const char* width : widths) {
			const std::string type = std::string(base) + width;
			size_t j = i + 1;
			if (s.compare(j, type.size(), type) != 0)
				continue;
			j += type.size();
			while (j < s.size() && isspace((unsigned char)s[j])) j++;
			if (j >= s.size() || s[j] != ')') continue;
			j++;
			while (j < s.size() && isspace((unsigned char)s[j])) j++;
			if (j < s.size() && s[j] == '(') {
				error = "line " + std::to_string(line) +
					": C-style vector literal (" + type + ")(...) reads as"
					" a comma-expression cast in MSL; write " + type + "(...)";
				return false;
			}
		}
	}
	return true;
}

/* Comments inside a parameter must not reach classification: a '*'
   in comment text would read as a pointer declarator. */
static std::string strip_comments(const std::string& text)
{
	std::string out;
	for (size_t i = 0; i < text.size(); ++i) {
		if (text.compare(i, 2, "/*") == 0) {
			const size_t end = text.find("*/", i + 2);
			if (end == std::string::npos)
				break;
			i = end + 1;
			continue;
		}
		if (text.compare(i, 2, "//") == 0) {
			const size_t end = text.find('\n', i + 2);
			if (end == std::string::npos)
				break;
			i = end;
			continue;
		}
		out.push_back(text[i]);
	}
	return out;
}

static std::string dialect_to_msl(const std::string& source)
{
	std::string out = source;

	/* Entry signatures. */
	size_t pos = 0;
	while ((pos = out.find("__kernel", pos)) != std::string::npos) {
		const size_t open = out.find('(', pos);
		if (open == std::string::npos)
			break;
		size_t close = open + 1;
		for (int depth = 1; close < out.size() && depth > 0; ++close) {
			if (out[close] == '(') depth++;
			if (out[close] == ')') depth--;
		}
		close--;  /* at the closing ')' */

		/* the kernel name is the identifier before the parameter list */
		size_t name_end = open;
		while (name_end > pos && isspace((unsigned char)out[name_end - 1]))
			name_end--;
		size_t name_begin = name_end;
		while (name_begin > pos &&
		       (isalnum((unsigned char)out[name_begin - 1]) || out[name_begin - 1] == '_'))
			name_begin--;
		const std::string kernel_name = out.substr(name_begin, name_end - name_begin);

		/* split parameters on top-level commas */
		std::vector<std::string> params;
		size_t start = open + 1;
		int depth = 0;
		for (size_t i = open + 1; i <= close; ++i) {
			if (out[i] == '(') depth++;
			if (out[i] == ')') depth--;
			if ((out[i] == ',' && depth == 0) || i == close) {
				params.push_back(out.substr(start, i - start));
				start = i + 1;
			}
		}

		/* Pointer and address-space qualified parameters bind as they
		   are; by-value parameters become members of the packed
		   struct and unpack into same-named locals. */
		std::string rebuilt, members, locals;
		for (std::string param : params) {
			param = strip_comments(param);
			const size_t first = param.find_first_not_of(" \t\n");
			const size_t last = param.find_last_not_of(" \t\n");
			if (first == std::string::npos)
				continue;
			param = param.substr(first, last - first + 1);

			if (param.find('*') != std::string::npos ||
			    param.find("__global") != std::string::npos ||
			    param.find("__local") != std::string::npos ||
			    param.find("__constant") != std::string::npos) {
				rebuilt += rebuilt.empty() ? param : ", " + param;
				continue;
			}
			if (param.rfind("const ", 0) == 0)
				param = param.substr(6);
			const size_t name_pos = param.find_last_of(" \t\n");
			if (name_pos == std::string::npos) {
				rebuilt += rebuilt.empty() ? param : ", " + param;
				continue;
			}
			std::string type = param.substr(0, param.find_last_not_of(" \t\n", name_pos) + 1);
			const std::string name = param.substr(name_pos + 1);
			members += "\t" + type + " " + name + ";\n";
			locals += "\tconst " + type + " " + name + " = __params." + name + ";\n";
		}

		/* Every kernel gets the params struct — the global work offset
		   rides in it even when there are no by-value parameters. */
		members += "\tuint3 __gwo;\n";
		std::string struct_def;
		const std::string struct_name = "__" + kernel_name + "_params";
		/* a prototype ahead of the definition emits the typedef once */
		if (out.find("} " + struct_name + ";") == std::string::npos)
			struct_def = "typedef struct {\n" + members + "} " + struct_name + ";\n";
		rebuilt += rebuilt.empty() ? "" : ", ";
		rebuilt += "constant " + struct_name + "& __params";
		const char* thread_args =
			"uint3 __gid [[thread_position_in_grid]], "
			"uint3 __lid [[thread_position_in_threadgroup]], "
			"uint3 __wgid [[threadgroup_position_in_grid]], "
			"uint3 __tpg [[threads_per_threadgroup]]";
		rebuilt += rebuilt.empty() ? thread_args : std::string(", ") + thread_args;

		out.replace(open + 1, close - open - 1, rebuilt);
		size_t cursor = open + 1 + rebuilt.size() + 1;  /* past ')' */

		/* unpack at the top of the body (prototypes have none) */
		const size_t brace = out.find_first_not_of(" \t\n", cursor);
		if (!locals.empty() && brace != std::string::npos && out[brace] == '{') {
			out.insert(brace + 1, "\n" + locals);
			cursor = brace + 2 + locals.size();
		}

		out.insert(pos, struct_def);
		pos = cursor + struct_def.size();
	}

	return out;
}
