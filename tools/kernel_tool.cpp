/* Build tool for kernel programs: checks one source and translates it
   for one target, as plain text or an embeddable byte array. The work
   is in frontend/.

   kernel_tool <input.husk> [-I <dir>]... [--native <dir>]...
               [--compat <file>]... --lang <opencl|msl|cuda|native|ispc>
               --program <name> [--profile] [--fast-math]
               (--name <symbol> | --text) [--table <file>] -o <output>
   kernel_tool <input> [-I <dir>]... --check
   kernel_tool <translation> --lang cuda --compile -o <output> [-- <option>...]

   Kernels are written in a subset of C++17 with address space
   qualifiers: __global, __constant, __local and __private.

   Extra compatibility headers go ahead of the target's own, in order.

   --table receives the C++ part of an ispc translation: the table of
   kernels that the application links.

   --compile turns a translation into the target's binary, for targets
   whose compiler is a library: PTX for cuda. The compiler receives the
   options behind --.

   Native roots hold the target language's replacements for portable
   includes, mirroring the include tree: "rt/query.h" resolves to
   <root>/rt/query.h when that exists. A replacement stands in for
   the portable file entirely.                                       */

#include "frontend/emit.h"
#include "frontend/parse.h"
#ifdef HUSK_HAVE_CUDA
#include "../src/husk_cuda.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace husk::frontend;

static bool read_text(const std::string& path, std::string& out)
{
	std::ifstream file(path);
	std::ostringstream text;
	text << file.rdbuf();
	out = text.str();
	if (file && !out.empty())
		return true;
	fprintf(stderr, "kernel_tool: cannot read %s\n", path.c_str());
	return false;
}

/* Compatibility headers ship beside the tool sources and are read at
   build time, so edits take effect without rebuilding the tool. */
static bool append_compat(const std::string& path, std::string& out)
{
	std::string text;
	if (!read_text(path, text))
		return false;
	out += "#line 1 \"husk: " + std::filesystem::path(path).filename().string() + "\"\n";
	out += text;
	if (out.back() != '\n')
		out.push_back('\n');
	return true;
}

static void emit_byte_array(FILE* file, const std::string& symbol, const std::string& text)
{
	fprintf(file, "static const unsigned char %s[] = {\n\t", symbol.c_str());
	for (size_t i = 0; i < text.size(); ++i) {
		fprintf(file, "0x%02x,", (unsigned char)text[i]);
		if ((i + 1) % 16 == 0)
			fprintf(file, "\n\t");
	}
	fprintf(file, "0x00\n};\n");
}

static int compile(const std::string& input, const std::string& lang, const std::string& output,
                   const std::vector<const char*>& options)
{
#ifdef HUSK_HAVE_CUDA
	if (lang == "cuda") {
		std::string source;
		if (!read_text(input, source))
			return 1;
		const std::string ptx = husk::cuda::compile_translation(
			std::filesystem::path(input).stem().string().c_str(), source.c_str(),
			options.data(), (int)options.size());
		if (ptx.empty())
			return 1;
		std::ofstream file(output, std::ios::binary);
		if (file.write(ptx.data(), (std::streamsize)ptx.size()).flush())
			return 0;
		fprintf(stderr, "kernel_tool: cannot write %s\n", output.c_str());
		return 1;
	}
#endif
	(void)input; (void)output; (void)options;
	fprintf(stderr, "kernel_tool: no compiler for '%s' in this build\n", lang.c_str());
	return 1;
}

static int usage()
{
	fprintf(stderr, "usage: kernel_tool <input> [-I <dir>]... [--native <dir>]... "
		"[--compat <file>]... --lang <opencl|msl|cuda|native|ispc> --program <name> [--profile] "
		"[--fast-math] (--name <symbol> | --text) [--table <file>] -o <output>\n"
		"       kernel_tool <input> [-I <dir>]... --check\n"
		"       kernel_tool <translation> --lang cuda --compile -o <output> [-- <option>...]\n");
	return 2;
}

int main(int argc, char** argv)
{
	ParseOptions source;
	EmitOptions emit;
	std::string output, lang, symbol, table;
	std::vector<std::string> compat_files;
	std::vector<const char*> compiler_options;
	bool text = false;
	bool check_only = false;
	bool compile_only = false;

	for (int i = 1; i < argc; ++i) {
		const char* arg = argv[i];
		if (strcmp(arg, "-I") == 0 && i + 1 < argc)
			source.include_dirs.push_back(argv[++i]);
		else if (strcmp(arg, "--native") == 0 && i + 1 < argc)
			source.native_dirs.push_back(argv[++i]);
		else if (strcmp(arg, "--compat") == 0 && i + 1 < argc)
			compat_files.push_back(argv[++i]);
		else if (strcmp(arg, "--lang") == 0 && i + 1 < argc)
			lang = argv[++i];
		else if (strcmp(arg, "--program") == 0 && i + 1 < argc)
			emit.program = argv[++i];
		else if (strcmp(arg, "--name") == 0 && i + 1 < argc)
			symbol = argv[++i];
		else if (strcmp(arg, "--table") == 0 && i + 1 < argc)
			table = argv[++i];
		else if (strcmp(arg, "-o") == 0 && i + 1 < argc)
			output = argv[++i];
		else if (strcmp(arg, "--text") == 0)
			text = true;
		else if (strcmp(arg, "--profile") == 0)
			emit.profile = true;
		else if (strcmp(arg, "--fast-math") == 0)
			emit.fast_math = true;
		else if (strcmp(arg, "--check") == 0)
			check_only = true;
		else if (strcmp(arg, "--compile") == 0)
			compile_only = true;
		else if (strcmp(arg, "--") == 0) {
			compiler_options.assign(argv + i + 1, argv + argc);
			break;
		}
		else if (arg[0] != '-' && source.input.empty())
			source.input = arg;
		else {
			fprintf(stderr, "kernel_tool: unknown argument '%s'\n", arg);
			return 2;
		}
	}
	if (compile_only)
		return source.input.empty() || output.empty() ? usage()
			: compile(source.input, lang, output, compiler_options);
	const Target* target = find_target(lang);
	if (source.input.empty() ||
	    (!check_only && (!target || output.empty() || emit.program.empty() ||
	                     (!text && symbol.empty()))))
		return usage();

	const std::string tools = HUSK_TOOL_DIR;
	source.prelude = tools + "/frontend/builtins.h";
	if (target)
		source.defines = target->features;
	if (emit.profile)
		source.defines.push_back("HUSK_PROF=1");

	Program program;
	if (!parse(source, program))
		return 1;
	if (check_only)
		return 0;
	if (program.entries.empty()) {
		fprintf(stderr, "%s: error: no kernel in this program\n", source.input.c_str());
		return 1;
	}

	const Translation translation = target->emit(program, emit);
	for (const Edit& error : translation.errors) {
		const File& file = program.files[(size_t)error.at.file];
		fprintf(stderr, "%s:%d: error: %s\n", file.path.c_str(), 1 + (int)std::count(
			file.text.begin(), file.text.begin() + error.at.begin, '\n'), error.text.c_str());
	}
	if (!translation.errors.empty())
		return 1;
	std::string translated = preface(*target, emit);
	for (const std::string& file : target->compat)
		compat_files.push_back(tools + "/" + file);
	for (const std::string& file : compat_files)
		if (!append_compat(file, translated))
			return 1;
	if (emit.fast_math)
		translated += target->fast_math;
	const std::string assembled = assemble(program, translation);
	if (target->check && !target->check(preface(*target, emit) + assembled, source.prelude))
		return 1;
	translated += assembled + kernel_args(program);

	if (!table.empty()) {
		std::string text;
		if (!append_compat(tools + "/native_abi.h", text))
			return 1;
		std::ofstream(table, std::ios::binary) << text << translation.table;
	}
	FILE* file = fopen(output.c_str(), "wb");
	if (!file) {
		fprintf(stderr, "kernel_tool: cannot write %s\n", output.c_str());
		return 1;
	}
	if (text)
		fwrite(translated.data(), 1, translated.size(), file);
	else
		emit_byte_array(file, symbol, translated);
	fclose(file);
	return 0;
}
