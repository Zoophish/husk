/* Build tool for kernel programs: resolves includes, prepends the
   target's compatibility header (msl_compat.h, cuda_compat.h),
   rewrites __kernel entry signatures where the target needs it, and
   emits plain text or an embeddable byte array.

   __kernel_rt marks an entry that traces rays through the rt
   extension. Every target but CUDA reads it as __kernel; CUDA emits
   it as an OptiX raygen program (see rewrite_entries_cuda).

   kernel_tool <input.cl> [-I <dir>]... [--native <dir>]... [--compat <file>]...
               --lang <opencl|msl|cuda> (--name <symbol> | --text)
               -o <output>

   Extra compatibility headers go ahead of the target's own, in order.

   Native roots hold the target language's replacements for portable
   includes, mirroring the include tree: "rt/query.cl" resolves to
   <root>/rt/query.cl when that exists. A replacement stands in for
   the portable file entirely.                                       */

#include <cctype>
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
                                const std::vector<std::string>& native_dirs,
                                const std::vector<std::string>& include_dirs)
{
	for (const std::string& dir : native_dirs) {
		if (std::filesystem::exists(dir + "/" + name))
			return dir + "/" + name;
	}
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
                             const std::vector<std::string>& native_dirs,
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
				std::string include_path =
					find_include(name, from_dir, native_dirs, include_dirs);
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
					if (!resolve_includes(include_path, native_dirs, include_dirs,
					                      visited, out))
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

/* HUSK_PROFILE builds prepend these lines; entries gain an injected
   __husk_prof parameter and the counting macro is live. */
static const char* PROF_DEFINES =
	"#define HUSK_PROF 1\n"
	"#define HUSK_PROF_ADD(zone, count) atomic_add(&__husk_prof[(zone)], (uint)(count))\n";

/* The entry keyword at pos, "__kernel" or "__kernel_rt" as a whole
   token; 0 when pos holds neither. */
static size_t entry_keyword(const std::string& s, size_t pos, bool* rt)
{
	const auto ident = [](char c) { return isalnum((unsigned char)c) || c == '_'; };
	if (s.compare(pos, 8, "__kernel") != 0 || (pos > 0 && ident(s[pos - 1])))
		return 0;
	size_t len = 8;
	if (s.compare(pos, 11, "__kernel_rt") == 0)
		len = 11;
	if (pos + len < s.size() && ident(s[pos + len]))
		return 0;
	*rt = len == 11;
	return len;
}

static size_t find_entry(const std::string& s, size_t pos, size_t* len, bool* rt)
{
	while ((pos = s.find("__kernel", pos)) != std::string::npos) {
		*len = entry_keyword(s, pos, rt);
		if (*len)
			return pos;
		pos += 8;
	}
	return std::string::npos;
}

/* Index just past the ')' closing the parameter list opened at open. */
static size_t match_paren(const std::string& s, size_t open)
{
	size_t i = open + 1;
	for (int depth = 1; i < s.size() && depth > 0; ++i) {
		if (s[i] == '(') depth++;
		if (s[i] == ')') depth--;
	}
	return i;
}

/* Index just past the '}' closing the body opened at open, skipping
   comments and literals. */
static size_t match_brace(const std::string& s, size_t open)
{
	int depth = 0;
	for (size_t i = open; i < s.size(); ++i) {
		const char c = s[i];
		if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
			const size_t end = s.find("*/", i + 2);
			i = end == std::string::npos ? s.size() : end + 1;
		} else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
			const size_t end = s.find('\n', i);
			i = end == std::string::npos ? s.size() : end;
		} else if (c == '"' || c == '\'') {
			for (++i; i < s.size() && s[i] != c; ++i)
				if (s[i] == '\\') ++i;
		} else if (c == '{') {
			depth++;
		} else if (c == '}') {
			if (--depth == 0)
				return i + 1;
		}
	}
	return std::string::npos;
}

static size_t line_of(const std::string& s, size_t pos)
{
	size_t line = 1;
	for (size_t i = 0; i < pos && i < s.size(); ++i)
		line += s[i] == '\n';
	return line;
}

/* Append a parameter to every __kernel signature (prototypes included,
   so declarations stay consistent); __kernel_rt entries too unless
   plain_only. */
static std::string append_entry_param(const std::string& source, const std::string& decl,
                                      bool plain_only = false)
{
	std::string out = source;
	size_t pos = 0, len;
	bool rt;
	while ((pos = find_entry(out, pos, &len, &rt)) != std::string::npos) {
		const size_t open = out.find('(', pos);
		if (open == std::string::npos)
			break;
		if (rt && plain_only) {
			pos = open;
			continue;
		}
		const size_t close = match_paren(out, open) - 1;
		const size_t body = out.find_first_not_of(" \t\n", open + 1);
		const bool empty = body != std::string::npos && out[body] == ')';
		const std::string param = std::string(empty ? "" : ", ") + decl;
		out.insert(close, param);
		pos = close + param.size() + 1;
	}
	return out;
}

/* Targets without a raygen form read __kernel_rt as __kernel. */
static std::string strip_rt_marker(const std::string& source)
{
	std::string out = source;
	size_t pos = 0, len;
	bool rt;
	while ((pos = find_entry(out, pos, &len, &rt)) != std::string::npos) {
		if (rt)
			out.erase(pos + 8, 3);
		pos += 8;
	}
	return out;
}

/* C-style vector literals are the one convention violation Metal
   accepts with the wrong meaning instead of rejecting: (float2)(x, y)
   parses in MSL as a comma-expression cast and broadcasts the last
   element. Catch them before translation. */
static bool check_vector_literals(const std::string& source, std::string& error)
{
	/* blank comments in place, preserving line numbers */
	std::string s = source;
	for (size_t i = 0; i + 1 < s.size(); ++i) {
		if (s[i] == '/' && (s[i + 1] == '*' || s[i + 1] == '/')) {
			const bool block = s[i + 1] == '*';
			size_t end = block ? s.find("*/", i + 2) : s.find('\n', i + 2);
			if (end == std::string::npos) end = s.size();
			else if (block) end += 2;
			for (size_t j = i; j < end; ++j)
				if (s[j] != '\n') s[j] = ' ';
			i = end - 1;
		}
	}
	static const char* bases[] = { "float", "int", "uint", "half", "char",
		"uchar", "short", "ushort", "long", "ulong", "double" };
	static const char* widths[] = { "2", "3", "4", "8", "16" };
	size_t line = 1;
	for (size_t i = 0; i < s.size(); ++i) {
		if (s[i] == '\n') { line++; continue; }
		if (s[i] != '(') continue;
		for (const char* base : bases)
		for (const char* width : widths) {
			const std::string type = std::string(base) + width;
			size_t j = i + 1;
			if (s.compare(j, type.size(), type) != 0)
				continue;
			j += type.size();
			while (j < s.size() && isspace((unsigned char)s[j])) j++;
			if (j >= s.size() || s[j] != ')') continue;
			j++;
			while (j < s.size() && isspace((unsigned char)s[j])) j++;
			if (j < s.size() && s[j] == '(') {
				error = "line " + std::to_string(line) +
					": C-style vector literal (" + type + ")(...) reads as"
					" a comma-expression cast in MSL; write " + type + "(...)";
				return false;
			}
		}
	}
	return true;
}

/* Comments inside a parameter must not reach classification: a '*'
   in comment text would read as a pointer declarator. */
static std::string strip_comments(const std::string& text)
{
	std::string out;
	for (size_t i = 0; i < text.size(); ++i) {
		if (text.compare(i, 2, "/*") == 0) {
			const size_t end = text.find("*/", i + 2);
			if (end == std::string::npos)
				break;
			i = end + 1;
			continue;
		}
		if (text.compare(i, 2, "//") == 0) {
			const size_t end = text.find('\n', i + 2);
			if (end == std::string::npos)
				break;
			i = end;
			continue;
		}
		out.push_back(text[i]);
	}
	return out;
}

/* MSL entry rewrite: thread-position arguments are appended, and
   by-value parameters pack into one generated struct — Metal gives a
   kernel 31 buffer bindings and every loose by-value argument would
   occupy one. The struct unpacks into same-named locals at function
   entry, so bodies compile unchanged, and carries the global work
   offset in a trailing __gwo member; the Metal backend packs staged
   arguments and the dispatch offset to the same layout. */
static std::string rewrite_entries_msl(const std::string& source)
{
	std::string out = source;

	size_t pos = 0, len;
	bool rt;
	while ((pos = find_entry(out, pos, &len, &rt)) != std::string::npos) {
		const size_t open = out.find('(', pos);
		if (open == std::string::npos)
			break;
		const size_t close = match_paren(out, open) - 1;  /* at the closing ')' */

		/* the kernel name is the identifier before the parameter list */
		size_t name_end = open;
		while (name_end > pos && isspace((unsigned char)out[name_end - 1]))
			name_end--;
		size_t name_begin = name_end;
		while (name_begin > pos &&
		       (isalnum((unsigned char)out[name_begin - 1]) || out[name_begin - 1] == '_'))
			name_begin--;
		const std::string kernel_name = out.substr(name_begin, name_end - name_begin);

		/* split parameters on top-level commas */
		std::vector<std::string> params;
		size_t start = open + 1;
		int depth = 0;
		for (size_t i = open + 1; i <= close; ++i) {
			if (out[i] == '(') depth++;
			if (out[i] == ')') depth--;
			if ((out[i] == ',' && depth == 0) || i == close) {
				params.push_back(out.substr(start, i - start));
				start = i + 1;
			}
		}

		/* Pointer and address-space qualified parameters bind as they
		   are; by-value parameters become members of the packed
		   struct and unpack into same-named locals. */
		std::string rebuilt, members, locals;
		for (std::string param : params) {
			param = strip_comments(param);
			const size_t first = param.find_first_not_of(" \t\n");
			const size_t last = param.find_last_not_of(" \t\n");
			if (first == std::string::npos)
				continue;
			param = param.substr(first, last - first + 1);

			if (param.find('*') != std::string::npos ||
			    param.find("__global") != std::string::npos ||
			    param.find("__local") != std::string::npos ||
			    param.find("__constant") != std::string::npos) {
				rebuilt += rebuilt.empty() ? param : ", " + param;
				continue;
			}
			if (param.rfind("const ", 0) == 0)
				param = param.substr(6);
			const size_t name_pos = param.find_last_of(" \t\n");
			if (name_pos == std::string::npos) {
				rebuilt += rebuilt.empty() ? param : ", " + param;
				continue;
			}
			std::string type = param.substr(0, param.find_last_not_of(" \t\n", name_pos) + 1);
			const std::string name = param.substr(name_pos + 1);
			members += "\t" + type + " " + name + ";\n";
			locals += "\tconst " + type + " " + name + " = __params." + name + ";\n";
		}

		/* Every kernel gets the params struct — the global work offset
		   rides in it even when there are no by-value parameters. */
		members += "\tuint3 __gwo;\n";
		std::string struct_def;
		const std::string struct_name = "__" + kernel_name + "_params";
		/* a prototype ahead of the definition emits the typedef once */
		if (out.find("} " + struct_name + ";") == std::string::npos)
			struct_def = "typedef struct {\n" + members + "} " + struct_name + ";\n";
		rebuilt += rebuilt.empty() ? "" : ", ";
		rebuilt += "constant " + struct_name + "& __params";
		const char* thread_args =
			"uint3 __gid [[thread_position_in_grid]], "
			"uint3 __lid [[thread_position_in_threadgroup]], "
			"uint3 __wgid [[threadgroup_position_in_grid]], "
			"uint3 __tpg [[threads_per_threadgroup]]";
		rebuilt += rebuilt.empty() ? thread_args : std::string(", ") + thread_args;

		out.replace(open + 1, close - open - 1, rebuilt);
		size_t cursor = open + 1 + rebuilt.size() + 1;  /* past ')' */

		/* unpack at the top of the body (prototypes have none) */
		const size_t brace = out.find_first_not_of(" \t\n", cursor);
		if (!locals.empty() && brace != std::string::npos && out[brace] == '{') {
			out.insert(brace + 1, "\n" + locals);
			cursor = brace + 2 + locals.size();
		}

		out.insert(pos, struct_def);
		pos = cursor + struct_def.size();
	}

	return out;
}

static std::string param_name(const std::string& param)
{
	size_t end = param.size();
	while (end > 0 && isspace((unsigned char)param[end - 1]))
		end--;
	size_t begin = end;
	while (begin > 0 && (isalnum((unsigned char)param[begin - 1]) || param[begin - 1] == '_'))
		begin--;
	return param.substr(begin, end - begin);
}

static std::string clean_param(const std::string& param)
{
	std::string out;
	for (char c : strip_comments(param)) {
		if (isspace((unsigned char)c)) {
			if (!out.empty() && out.back() != ' ')
				out.push_back(' ');
		} else {
			out.push_back(c);
		}
	}
	if (!out.empty() && out.back() == ' ')
		out.pop_back();
	return out;
}

/* Without const qualifiers, so a struct of the parameters is default
   constructible. */
static std::string strip_const(const std::string& param)
{
	std::string out = param;
	size_t pos = 0;
	while ((pos = out.find("const", pos)) != std::string::npos) {
		const bool word = (pos == 0 || !isalnum((unsigned char)out[pos - 1])) &&
		                  (pos + 5 >= out.size() || !isalnum((unsigned char)out[pos + 5])) &&
		                  !(pos > 0 && out[pos - 1] == '_');
		if (!word) {
			pos += 5;
			continue;
		}
		size_t end = pos + 5;
		while (end < out.size() && out[end] == ' ')
			end++;
		out.erase(pos, end - pos);
	}
	return out;
}

/* CUDA entry rewrite. Plain entries take the global work offset as a
   trailing parameter and compile only outside HUSK_OPTIX. A
   __kernel_rt entry becomes an OptiX raygen program under its own
   HUSK_OPTIX_ENTRY_<name> define: its parameters form a launch params
   struct at __husk_params that unpacks into same-named locals, so the
   body compiles unchanged, and the runtime packs staged arguments to
   the same layout. */
static bool rewrite_entries_cuda(const std::string& source, std::string& out, std::string& error)
{
	out.clear();
	size_t cursor = 0, pos, len;
	bool rt;
	while ((pos = find_entry(source, cursor, &len, &rt)) != std::string::npos) {
		const size_t open = source.find('(', pos);
		if (open == std::string::npos)
			break;
		const size_t close = match_paren(source, open);
		const size_t after = source.find_first_not_of(" \t\n", close);
		const bool prototype = after == std::string::npos || source[after] != '{';
		out.append(source, cursor, pos - cursor);

		if (prototype) {
			/* a declaration is inert in both compiles */
			out.append("__kernel");
			cursor = pos + len;
			continue;
		}

		const size_t end = match_brace(source, after);
		if (end == std::string::npos) {
			error = "line " + std::to_string(line_of(source, pos)) + ": unterminated entry body";
			return false;
		}
		const std::string signature = source.substr(pos + len, open - pos - len);

		if (!rt) {
			out += "\n#ifndef HUSK_OPTIX\n#line " + std::to_string(line_of(source, pos)) + "\n";
			out += "__kernel" + signature + source.substr(open, end - open);
			out += "\n#endif\n#line " + std::to_string(line_of(source, end)) + "\n";
			cursor = end;
			continue;
		}

		size_t name_end = open;
		while (name_end > pos && isspace((unsigned char)source[name_end - 1]))
			name_end--;
		size_t name_begin = name_end;
		while (name_begin > pos &&
		       (isalnum((unsigned char)source[name_begin - 1]) || source[name_begin - 1] == '_'))
			name_begin--;
		const std::string name = source.substr(name_begin, name_end - name_begin);

		std::vector<std::string> params;
		size_t start = open + 1;
		int depth = 0;
		for (size_t i = open + 1; i < close; ++i) {
			if (source[i] == '(') depth++;
			if (source[i] == ')') depth--;
			if ((source[i] == ',' && depth == 0) || i == close - 1) {
				const std::string param = clean_param(source.substr(start, i - start));
				if (!param.empty())
					params.push_back(param);
				start = i + 1;
			}
		}

		std::string members, locals, defines;
		for (const std::string& param : params) {
			if (param.find("__local") != std::string::npos) {
				error = "line " + std::to_string(line_of(source, pos)) + ": __kernel_rt " +
					name + " takes a __local parameter; ray tracing entries have no local memory";
				return false;
			}
			const std::string pname = param_name(param);
			members += "\t" + strip_const(param) + ";\n";
			if (pname == "__husk_prof")
				defines += "#define __husk_prof (__husk_params.__husk_prof)\n";
			else
				locals += "\t" + param + " = __husk_params." + pname + ";\n";
		}
		members += "\t__husk_gwo_t __gwo;\n";
		locals += "\tconst __husk_gwo_t __gwo = __husk_params.__gwo;\n";

		const std::string struct_name = "__" + name + "_params";
		out += "\n#ifdef HUSK_OPTIX_ENTRY_" + name + "\n";
		out += "struct " + struct_name + " {\n" + members + "};\n";
		out += "extern \"C\" { __constant__ " + struct_name + " __husk_params; }\n";
		out += defines;
		out += "extern \"C\" __global__ void __raygen__" + name + "()\n{\n" + locals;
		out += "#line " + std::to_string(line_of(source, after)) + "\n";
		out.append(source, after + 1, end - after - 1);
		out += "\n#endif\n#line " + std::to_string(line_of(source, end)) + "\n";
		cursor = end;
	}
	out.append(source, cursor, std::string::npos);
	return true;
}

/* OpenCL swizzles map to the accessor methods in cuda_compat.h. */
static std::string rewrite_swizzles_cuda(std::string out)
{
	static const char* swizzles[] = { "xyz", "xy", "zw" };
	const auto ident = [](char c) { return isalnum((unsigned char)c) || c == '_'; };
	for (const char* name : swizzles) {
		const std::string from = std::string(".") + name;
		const std::string to = std::string("._") + name + "()";
		size_t pos = 0;
		while ((pos = out.find(from, pos)) != std::string::npos) {
			const size_t end = pos + from.size();
			if (end < out.size() && ident(out[end])) {
				pos = end;
				continue;
			}
			out.replace(pos, from.size(), to);
			pos += to.size();
		}
	}
	return out;
}

/* Compatibility headers ship beside the tool sources and are read at
   build time, so edits take effect without rebuilding the tool. */
static std::string read_compat(const char* name)
{
	std::string text = read_file(std::string(HUSK_TOOL_DIR) + "/" + name);
	if (text.empty())
		fprintf(stderr, "kernel_tool: cannot read %s/%s\n", HUSK_TOOL_DIR, name);
	else if (text.back() != '\n')
		text.push_back('\n');
	return text;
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
	std::vector<std::string> native_dirs;
	std::vector<std::string> compat_files;
	bool text = false;
	bool profile = false;

	for (int i = 1; i < argc; ++i) {
		const char* arg = argv[i];
		if (strcmp(arg, "-I") == 0 && i + 1 < argc)
			include_dirs.push_back(argv[++i]);
		else if (strcmp(arg, "--native") == 0 && i + 1 < argc)
			native_dirs.push_back(argv[++i]);
		else if (strcmp(arg, "--compat") == 0 && i + 1 < argc)
			compat_files.push_back(argv[++i]);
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
	if (input.empty() || output.empty() ||
	    (lang != "opencl" && lang != "msl" && lang != "cuda") ||
	    (!text && symbol.empty())) {
		fprintf(stderr, "usage: kernel_tool <input.cl> [-I <dir>]... [--native <dir>]... "
			"[--compat <file>]... --lang <opencl|msl|cuda> (--name <symbol> | --text) "
			"-o <output>\n");
		return 2;
	}

	std::string resolved;
	std::vector<std::string> visited;
	if (!resolve_includes(input, native_dirs, include_dirs, visited, resolved))
		return 1;

	std::string check_error;
	if (!check_vector_literals(resolved, check_error)) {
		fprintf(stderr, "kernel_tool: %s: %s\n",
			input.c_str(), check_error.c_str());
		return 1;
	}

	if (profile)
		resolved = append_entry_param(resolved, "__global uint *__husk_prof");

	std::string compat;
	for (const std::string& file : compat_files) {
		const std::string text = read_file(file);
		if (text.empty()) {
			fprintf(stderr, "kernel_tool: cannot read %s\n", file.c_str());
			return 1;
		}
		compat += text;
		if (text.back() != '\n')
			compat.push_back('\n');
	}
	compat += read_compat((lang + "_compat.h").c_str());
	if (compat.empty())
		return 1;
	std::string rewritten = resolved;
	if (lang == "msl") {
		rewritten = rewrite_entries_msl(strip_rt_marker(resolved));
	} else if (lang == "cuda") {
		std::string entries;
		if (!rewrite_entries_cuda(
		        append_entry_param(resolved, "const __husk_gwo_t __gwo", true),
		        entries, check_error)) {
			fprintf(stderr, "kernel_tool: %s: %s\n", input.c_str(), check_error.c_str());
			return 1;
		}
		rewritten = rewrite_swizzles_cuda(entries);
	} else {
		rewritten = strip_rt_marker(resolved);
	}
	const std::string translated =
		(profile ? PROF_DEFINES : "") + compat + "#line 1\n" + rewritten;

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
