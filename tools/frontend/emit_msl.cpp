#include "emit.h"

namespace husk { namespace frontend {

/* Value parameters are packed into one generated struct, because Metal
   limits a kernel to 31 buffer bindings. The struct is unpacked into
   locals with the original names. Its last member, __gwo, is the global
   work offset. The Metal backend packs arguments with the same layout.
   __item holds the thread positions and implements the work-item
   queries. */
Translation emit_msl(const Program& program, const EmitOptions& options)
{
	Translation t;
	rewrite_keywords(program, "kernel", t);
	rewrite_queries(program,
		{ "get_global_id", "get_local_id", "get_group_id", "get_local_size" }, t);
	for (const Entry& entry : program.entries) {
		if (!entry.defined) {
			t.edits.push_back({ entry.whole, "" });
			continue;
		}
		std::string bindings, members, locals;
		for (const Parameter& p : entry.parameters) {
			if (p.is_buffer) {
				bindings += p.declaration + ", ";
				continue;
			}
			members += "\t" + p.type + " " + p.name + ";\n";
			locals += std::string("\t") + (p.is_const ? "const " : "") + p.type + " " + p.name +
				" = __params." + p.name + ";\n";
		}
		if (options.profile)
			bindings += "__global uint* __husk_prof, ";

		const std::string params = "__" + entry.name + "_params";
		t.edits.push_back({ { entry.whole.file, entry.whole.begin, entry.whole.begin },
			"struct " + params + " {\n" + members + "\tuint3 __gwo;\n};\n" });
		t.edits.push_back({ entry.parameter_list, bindings +
			"constant " + params + "& __params, "
			"uint3 __gid [[thread_position_in_grid]], "
			"uint3 __lid [[thread_position_in_threadgroup]], "
			"uint3 __wgid [[threadgroup_position_in_grid]], "
			"uint3 __tpg [[threads_per_threadgroup]]" });
		locals += "\tconst __husk_work_item __item = "
			"{ __gid + __params.__gwo, __lid, __wgid, __tpg };\n"
			"\t(void)__item;\n";
		t.edits.push_back({ { entry.whole.file, entry.body, entry.body }, "\n" + locals });
	}
	t.epilogue = layout_assertions(program);
	return t;
}

} } /* namespace husk::frontend */
