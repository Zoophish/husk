#pragma once
#include "clang.h"

namespace husk { namespace frontend {

/* Prints diagnostics to stderr as file:line:column: error: message.
   Warnings do not stop the translation. */
class Diagnostics {
public:
	int errors() const { return m_errors; }

	void error(CXSourceLocation location, const std::string& message);
	void error(CXCursor cursor, const std::string& message);
	void warning(CXCursor cursor, const std::string& message);

	/* Reports Clang's errors for the unit. */
	void add_from(CXTranslationUnit unit);

private:
	void print(CXSourceLocation location, const char* severity, const std::string& message);

	int m_errors = 0;
};

} } /* namespace husk::frontend */
