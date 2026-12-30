#include "emit.h"

#include <algorithm>
#include <set>

namespace husk { namespace frontend {

static const Target TARGETS[] = {
	{ "opencl", { "compat/opencl_compat.h" }, {}, "", emit_opencl, check_opencl },
	{ "msl", { "compat/msl_compat.h" }, { "HUSK_HAVE_SUB_GROUPS" },
		"#pragma METAL fp math_mode(fast)\n", emit_msl, nullptr },
	{ "cuda", { "compat/cuda_compat.h", "compat/vector_compat.h" }, { "HUSK_HAVE_SUB_GROUPS" },
		"", emit_cuda, nullptr },
	{ "ispc", { "compat/ispc_compat.h" }, {}, "", emit_ispc, nullptr },
	{ "native", { "native_abi.h", "compat/native_compat.h", "compat/vector_compat.h" }, {},
		"#if defined(__clang__)\n#pragma clang fp contract(fast) reassociate(on)\n"
		"#elif defined(_MSC_VER)\n#pragma float_control(precise, off)\n#endif\n", emit_native, nullptr },
};

const Target* find_target(const std::string& name)
{
	for (const Target& target : TARGETS)
		if (name == target.name)
			return &target;
	return nullptr;
}

namespace {

class Assembler {
public:
	Assembler(const Program& program, const Translation& translation)
		: m_program(program), m_translation(translation) {}

	std::string out;

	void add_file(int index)
	{
		const File& file = m_program.files[(size_t)index];
		if (file.guarded && !m_added.insert(index).second)
			return;

		struct Splice {
			unsigned begin;
			unsigned end;
			const Include* include;
			const Edit* edit;
		};
		std::vector<Splice> splices;
		for (const Include& include : file.includes)
			splices.push_back({ include.begin, include.end, &include, nullptr });
		for (const Edit& edit : m_translation.edits)
			if (edit.at.file == index)
				splices.push_back({ edit.at.begin, edit.at.end, nullptr, &edit });
		/* apply insertions before replacements at the same position */
		std::stable_sort(splices.begin(), splices.end(),
			[](const Splice& a, const Splice& b) {
				return a.begin != b.begin ? a.begin < b.begin : a.end < b.end; });

		mark_line(file, 0);
		unsigned cursor = 0;
		for (const Splice& splice : splices) {
			out.append(file.text, cursor, splice.begin - cursor);
			cursor = splice.end;
			if (splice.include && splice.include->file < 0)
				continue;
			if (splice.include) {
				add_file(splice.include->file);
				mark_line(file, cursor);
				continue;
			}
			out += splice.edit->text;
			const auto lines = [](const char* begin, const char* end) {
				return std::count(begin, end, '\n');
			};
			const std::string& text = splice.edit->text;
			if (lines(text.data(), text.data() + text.size()) !=
			    lines(file.text.data() + splice.begin, file.text.data() + splice.end))
				mark_line(file, cursor);
		}
		out.append(file.text, cursor, std::string::npos);
	}

private:
	/* Emits a #line directive for the text at offset. */
	void mark_line(const File& file, unsigned offset)
	{
		const auto line = 1 + std::count(file.text.begin(), file.text.begin() + offset, '\n');
		std::string path;
		for (char c : file.path)
			path += c == '\\' ? "/" : std::string(1, c);
		if (!out.empty() && out.back() != '\n')
			out += '\n';
		out += "#line " + std::to_string(line) + " \"" + path + "\"\n";
	}

	const Program& m_program;
	const Translation& m_translation;
	std::set<int> m_added;
};

} /* anonymous namespace */

std::string assemble(const Program& program, const Translation& translation)
{
	Assembler assembler(program, translation);
	assembler.add_file(0);
	if (!translation.epilogue.empty())
		assembler.out += "\n#line 1 \"husk: generated\"\n" + translation.epilogue;
	return assembler.out;
}

std::string parameter_list(const Entry& entry, const EmitOptions& options, const std::string& extra)
{
	std::string out;
	const auto add = [&](const std::string& declaration) {
		out += (out.empty() ? "" : ", ") + declaration;
	};
	for (const Parameter& p : entry.parameters)
		add(p.declaration);
	if (options.profile)
		add("__global uint* __husk_prof");
	if (!extra.empty())
		add(extra);
	return out;
}

std::string preface(const Target& target, const EmitOptions& options)
{
	std::string out = "#define HUSK_KERNEL 1\n";
	for (const std::string& feature : target.features)
		out += "#define " + feature + " 1\n";
	if (options.fast_math)
		out += "#define HUSK_FAST_MATH 1\n";   /* read by source_has_fast_math() in src/backend.h */
	if (options.profile)
		out += "#define HUSK_PROF 1\n"
			"#define HUSK_PROF_ADD(zone, count) atomic_add(&__husk_prof[(zone)], (uint)(count))\n";
	else
		out += "#define HUSK_PROF 0\n#define HUSK_PROF_ADD(zone, count)\n";
	return out;
}

static std::string text_at(const Program& program, const Span& at)
{
	return program.files[(size_t)at.file].text.substr(at.begin, at.end - at.begin);
}

void rewrite_keywords(const Program& program, const std::string& kernel, Translation& translation)
{
	for (const Entry& entry : program.entries)
		if (entry.defined)
			translation.edits.push_back({ entry.keyword, kernel });
}

void rewrite_queries(const Program& program, const std::vector<std::string>& names,
                     Translation& translation)
{
	for (const Span& at : program.work_item_queries)
		if (std::find(names.begin(), names.end(), text_at(program, at)) != names.end())
			translation.edits.push_back({ { at.file, at.begin, at.begin }, "__item." });
}

void declare_local_variables(const Program& program, const std::string& storage,
                             Translation& translation)
{
	for (const Span& declaration : program.local_variables)
		translation.edits.push_back(
			{ { declaration.file, declaration.begin, declaration.begin }, storage + " " });
}

void rewrite_swizzles(const Program& program, Translation& translation)
{
	for (const Swizzle& swizzle : program.swizzles) {
		const Span& at = swizzle.name;
		translation.edits.push_back(
			{ at, (swizzle.assigned ? "_set_" : "_") + text_at(program, at) + "()" });
	}
}

std::string layout_assertions(const Program& program)
{
	std::string out;
	for (const Record& record : program.records)
		out += "static_assert(sizeof(" + record.name + ") == " + std::to_string(record.size) +
			" && alignof(" + record.name + ") == " + std::to_string(record.align) +
			", \"" + record.name + " has a different layout on this target\");\n";
	return out;
}

} } /* namespace husk::frontend */
