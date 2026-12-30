#include "emit.h"

namespace husk { namespace frontend {

/* Kernels become ordinary functions that take the current item as
   __item. The translation ends with one wrapper per kernel, which
   unpacks the arguments and loops over a row of items, and a table of
   the wrappers for the native backend. The loop counts global ids,
   which lets compilers see that a[get_global_id(0)] is consecutive and
   vectorise it. A work group runs on a single thread, so
   __local variables are thread-local. */
Translation emit_native(const Program& program, const EmitOptions& options)
{
	Translation t;
	rewrite_swizzles(program, t);
	rewrite_keywords(program, "static inline", t);
	rewrite_queries(program,
		{ "get_global_id", "get_local_id", "get_group_id", "get_local_size" }, t);
	declare_local_variables(program, "static thread_local", t);

	std::string wrappers, table;
	for (const Entry& entry : program.entries) {
		if (!entry.defined) {
			t.edits.push_back({ entry.whole, "" });
			continue;
		}
		t.edits.push_back({ entry.parameter_list,
			parameter_list(entry, options, "const __husk_work_item& __item") });

		std::string locals, arguments;
		size_t index = 0;
		const auto add = [&](const std::string& type) {
			const std::string name = "a" + std::to_string(index);
			locals += "\t" + type + " const " + name + " = *(" + type + " const*)args[" +
				std::to_string(index) + "];\n";
			arguments += name + ", ";
			index++;
		};
		for (const Parameter& p : entry.parameters)
			add(!p.is_buffer ? p.type : (p.is_const ? "const " : "") + p.type + "*");
		if (options.profile)
			add("uint*");

		const std::string wrapper = "__husk_run_" + entry.name;
		wrappers += "static void " + wrapper +
			"(husk::native::Item* item, uint32_t count, const void* const* args)\n"
			"{\n\t(void)args;\n" + locals +
			(entry.has_barriers ? "\t__husk_item = item;\n" : "") +
			"\tconst husk::native::Item first = *item;\n"
			"\tconst uint end = first.global_id[0] + count;\n"
			"\t__HUSK_INDEPENDENT\n"
			"\tfor (uint x = first.global_id[0]; x < end; ++x)\n\t\t" +
			entry.name + "(" + arguments + "__husk_work_item{ first, x });\n}\n";
		table += "\t{ \"" + entry.name + "\", " + wrapper + ", " +
			(entry.has_barriers ? "true" : "false") + " },\n";
	}
	t.epilogue = layout_assertions(program) + wrappers +
		"const husk::native::Entry __husk_entries[] = {\n" + table +
		"\t{ nullptr, nullptr, false }\n};\n"
		"} /* anonymous namespace, opened in compat/native_compat.h */\n"
		"__husk_export const husk::NativeProgram husk_native_program_" + options.program +
		" = { __husk_entries,\nR\"husk(" + kernel_args(program) + ")husk\" };\n";
	return t;
}

} } /* namespace husk::frontend */
