#include "diagnostics.h"

#include <cstdio>

namespace husk { namespace frontend {

void Diagnostics::print(CXSourceLocation location, const char* severity,
                        const std::string& message)
{
	const Position p = position_of(location);
	if (p.file)
		fprintf(stderr, "%s:%u:%u: %s: %s\n", to_string(clang().getFileName(p.file)).c_str(),
			p.line, p.column, severity, message.c_str());
	else
		fprintf(stderr, "kernel_tool: %s: %s\n", severity, message.c_str());
}

void Diagnostics::error(CXSourceLocation location, const std::string& message)
{
	m_errors++;
	print(location, "error", message);
}

void Diagnostics::error(CXCursor cursor, const std::string& message)
{
	error(clang().getRangeStart(clang().getCursorExtent(cursor)), message);
}

void Diagnostics::warning(CXCursor cursor, const std::string& message)
{
	print(clang().getRangeStart(clang().getCursorExtent(cursor)), "warning", message);
}

void Diagnostics::add_from(CXTranslationUnit unit)
{
	const unsigned count = clang().getNumDiagnostics(unit);
	for (unsigned i = 0; i < count; ++i) {
		CXDiagnostic diagnostic = clang().getDiagnostic(unit, i);
		if (clang().getDiagnosticSeverity(diagnostic) >= CXDiagnostic_Error)
			error(clang().getDiagnosticLocation(diagnostic),
				to_string(clang().getDiagnosticSpelling(diagnostic)));
		clang().disposeDiagnostic(diagnostic);
	}
}

} } /* namespace husk::frontend */
