/* Build-time kernel tool: resolves includes, translates the dialect
   per backend, and emits either plain source or an embeddable byte
   array.

   kernel_tool <input.cl> [-I <dir>]... --lang <opencl|msl>
               (--name <symbol> | --text) -o <output>            */

#include "kernel_dialect.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string read_file(const std::string& path)
{
	std::ifstream file(path);
	if (!file.is_open())
		return "";
	std::ostringstream ss;
	ss << file.rdbuf();
	return ss.str();
}

static std::string find_include(const std::string& name, const std::string& from_dir,
                                const std::vector<std::string>& include_dirs)
{
	if (std::filesystem::exists(from_dir + "/" + name))
		return from_dir + "/" + name;
	for (const std::string& dir : include_dirs) {
		if (std::filesystem::exists(dir + "/" + name))
			return dir + "/" + name;
	}
	return "";
}

/* Inline quoted includes; angle-bracket includes are left alone.
   Guarded files splice once; guard-less files are textual fragments
   (parameter blocks) and splice at every occurrence. Relative includes
   resolve against the including file's directory, then the -I list. */
static bool resolve_includes(const std::string& path,
                             const std::vector<std::string>& include_dirs,
                             std::vector<std::string>& visited,
                             std::string& out)
{
	const std::string source = read_file(path);
	if (source.empty()) {
		fprintf(stderr, "kernel_tool: cannot read %s\n", path.c_str());
		return false;
	}
	const std::string from_dir = std::filesystem::path(path).parent_path().string();

	size_t line_start = 0;
	while (line_start < source.size()) {
		size_t line_end = source.find('\n', line_start);
		if (line_end == std::string::npos)
			line_end = source.size();
		const std::string line = source.substr(line_start, line_end - line_start);

		size_t cursor = line.find_first_not_of(" \t");
		bool inlined = false;
		if (cursor != std::string::npos && line.compare(cursor, 8, "#include") == 0) {
			const size_t quote_open = line.find('"', cursor + 8);
			const size_t quote_close =
				quote_open == std::string::npos ? std::string::npos
				                                : line.find('"', quote_open + 1);
			if (quote_close != std::string::npos) {
				const std::string name =
					line.substr(quote_open + 1, quote_close - quote_open - 1);
				std::string include_path = find_include(name, from_dir, include_dirs);
				if (include_path.empty()) {
					fprintf(stderr, "kernel_tool: cannot resolve #include \"%s\" from %s\n",
						name.c_str(), path.c_str());
					return false;
				}
				include_path = std::filesystem::canonical(include_path).string();

				bool seen = false;
				for (const std::string& previous : visited)
					seen = seen || previous == include_path;
				if (!seen) {
					const std::string content = read_file(include_path);
					const bool guarded =
						content.find("#pragma once") != std::string::npos ||
						content.find("#ifndef") != std::string::npos;
					if (guarded)
						visited.push_back(include_path);
					if (!resolve_includes(include_path, include_dirs, visited, out))
						return false;
				}
				inlined = true;
			}
		}
		if (!inlined) {
			out.append(line);
			out.push_back('\n');
		}
		line_start = line_end + 1;
	}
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

int main(int argc, char** argv)
{
	std::string input, output, lang, symbol;
	std::vector<std::string> include_dirs;
	bool text = false;
	bool profile = false;

	for (int i = 1; i < argc; ++i) {
		const char* arg = argv[i];
		if (strcmp(arg, "-I") == 0 && i + 1 < argc)
			include_dirs.push_back(argv[++i]);
		else if (strcmp(arg, "--lang") == 0 && i + 1 < argc)
			lang = argv[++i];
		else if (strcmp(arg, "--name") == 0 && i + 1 < argc)
			symbol = argv[++i];
		else if (strcmp(arg, "-o") == 0 && i + 1 < argc)
			output = argv[++i];
		else if (strcmp(arg, "--text") == 0)
			text = true;
		else if (strcmp(arg, "--profile") == 0)
			profile = true;
		else if (arg[0] != '-' && input.empty())
			input = arg;
		else {
			fprintf(stderr, "kernel_tool: unknown argument '%s'\n", arg);
			return 2;
		}
	}
	if (input.empty() || output.empty() || (lang != "opencl" && lang != "msl") ||
	    (!text && symbol.empty())) {
		fprintf(stderr, "usage: kernel_tool <input.cl> [-I <dir>]... "
			"--lang <opencl|msl> (--name <symbol> | --text) -o <output>\n");
		return 2;
	}

	std::string resolved;
	std::vector<std::string> visited;
	if (!resolve_includes(input, include_dirs, visited, resolved))
		return 1;

	std::string dialect_error;
	if (!dialect_check(resolved, dialect_error)) {
		fprintf(stderr, "kernel_tool: %s: %s\n",
			input.c_str(), dialect_error.c_str());
		return 1;
	}

	/* OpenCL stays uninjected; its runtime injects at compile */
	if (profile && lang == "msl")
		resolved = dialect_inject_prof(resolved);
	const std::string translated = lang == "msl"
		? (profile ? PROF_PRELUDE : "") + (MSL_PRELUDE + dialect_to_msl(resolved))
		: resolved;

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
