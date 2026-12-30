#include "clang.h"
#include "emit.h"

#include <cstdio>

namespace husk { namespace frontend {

Translation emit_opencl(const Program& program, const EmitOptions& options)
{
	Translation t;
	rewrite_keywords(program, "__kernel", t);
	for (const Entry& entry : program.entries)
		if (options.profile)
			t.edits.push_back({ entry.parameter_list, parameter_list(entry, options) });
	return t;
}

/* Parses the translation as OpenCL C and reports errors, which finds C++
   features that OpenCL does not support. #line directives map errors to
   the kernel source. */
bool check_opencl(const std::string& source, const std::string& builtins)
{
	static const char* NAME = "translation.cl";
	const std::string text =
		"#pragma clang attribute push(__attribute__((overloadable)), apply_to = function)\n"
		"#include \"" + builtins + "\"\n"
		"#pragma clang attribute pop\n" + source;
	const char* const args[] = { "-target", "spir64", "-cl-no-stdinc", "-x", "cl", "-cl-std=CL1.2" };
	CXUnsavedFile file = { NAME, text.data(), (unsigned long)text.size() };
	CXIndex index = clang().createIndex(0, 0);
	CXTranslationUnit unit = nullptr;
	bool ok = clang().parseTranslationUnit2(index, NAME, args, sizeof(args) / sizeof(args[0]),
		&file, 1, CXTranslationUnit_None, &unit) == CXError_Success;
	const unsigned count = ok ? clang().getNumDiagnostics(unit) : 0;
	for (unsigned i = 0; i < count; ++i) {
		CXDiagnostic diagnostic = clang().getDiagnostic(unit, i);
		if (clang().getDiagnosticSeverity(diagnostic) >= CXDiagnostic_Error) {
			CXString path;
			unsigned line = 0, column = 0;
			clang().getPresumedLocation(clang().getDiagnosticLocation(diagnostic),
				&path, &line, &column);
			fprintf(stderr, "%s:%u:%u: error: not valid OpenCL C: %s\n", to_string(path).c_str(),
				line, column, to_string(clang().getDiagnosticSpelling(diagnostic)).c_str());
			ok = false;
		}
		clang().disposeDiagnostic(diagnostic);
	}
	if (unit)
		clang().disposeTranslationUnit(unit);
	clang().disposeIndex(index);
	return ok;
}

} } /* namespace husk::frontend */
