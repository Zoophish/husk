#include "emit.h"

namespace husk { namespace frontend {

/* Emits a plain kernel. The global work offset is a trailing parameter,
   __item, which implements get_global_id(). Plain kernels compile only
   when HUSK_OPTIX is not defined. */
static void emit_plain(const Entry& entry, const EmitOptions& options, Translation& t)
{
	const int file = entry.whole.file;
	t.edits.push_back({ entry.keyword, "extern \"C\" __global__" });
	t.edits.push_back({ { file, entry.whole.begin, entry.whole.begin }, "\n#ifndef HUSK_OPTIX\n" });
	t.edits.push_back({ entry.parameter_list,
		parameter_list(entry, options, "const __husk_work_item __item") });
	t.edits.push_back({ { file, entry.whole.end, entry.whole.end }, "\n#endif\n" });
}

/* Emits a __kernel_rt entry as an OptiX raygen program, compiled when
   HUSK_OPTIX is defined. The parameters become a struct, __<name>_launch,
   which is unpacked into locals with the original names. The runtime packs
   arguments with the same layout. */
static void emit_raygen(const Entry& entry, const EmitOptions& options, Translation& t)
{
	const std::string params = "__" + entry.name + "_params";
	const std::string launch = "__" + entry.name + "_launch";
	std::string members, locals;
	for (const Parameter& p : entry.parameters) {
		const std::string type = p.is_buffer
			? std::string(p.is_const ? "const " : "") + p.type + "*" : p.type;
		members += "\t" + type + " " + p.name + ";\n";
		locals += std::string("\t") + (p.is_const && !p.is_buffer ? "const " : "") +
			type + " " + p.name + " = " + launch + "." + p.name + ";\n";
	}
	if (options.profile) {
		members += "\tuint* __husk_prof;\n";
		locals += "\tuint* __husk_prof = " + launch + ".__husk_prof;\n";
	}
	members += "\t__husk_launch_item __item;\n";
	locals += "\tconst __husk_launch_item __item = " + launch + ".__item;\n";

	t.edits.push_back({ { entry.whole.file, entry.whole.begin, entry.body },
		"\n#ifdef HUSK_OPTIX\n"
		"struct " + params + " {\n" + members + "};\n"
		"extern \"C\" { __constant__ " + params + " " + launch + "; }\n"
		"extern \"C\" __global__ void __raygen__" + entry.name + "()\n{\n" + locals });
	t.edits.push_back({ { entry.whole.file, entry.whole.end, entry.whole.end }, "\n#endif\n" });
}

Translation emit_cuda(const Program& program, const EmitOptions& options)
{
	Translation t;
	rewrite_swizzles(program, t);
	rewrite_queries(program, { "get_global_id" }, t);
	declare_local_variables(program, "__shared__", t);
	for (const Entry& entry : program.entries) {
		if (!entry.defined)
			t.edits.push_back({ entry.whole, "" });
		else if (entry.traces_rays)
			emit_raygen(entry, options, t);
		else
			emit_plain(entry, options, t);
	}
	t.epilogue += layout_assertions(program);
	return t;
}

} } /* namespace husk::frontend */
