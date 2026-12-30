#pragma once
#include "program.h"

namespace husk { namespace frontend {

struct ParseOptions {
	std::string input;
	std::vector<std::string> include_dirs;
	/* Directories of native replacements for portable includes. Each
	   mirrors the include tree. */
	std::vector<std::string> native_dirs;
	std::vector<std::string> defines;
	std::string prelude;        /* path of builtins.h */
};

/* Parses and checks a kernel source. Prints errors to stderr as
   file:line:column: error: message and returns false if there were any. */
bool parse(const ParseOptions& options, Program& program);

} } /* namespace husk::frontend */
