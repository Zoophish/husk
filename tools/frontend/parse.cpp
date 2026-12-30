#include "parse.h"
#include "check.h"
#include "clang.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace husk { namespace frontend {

namespace fs = std::filesystem;

namespace {

/* A native replacement for a portable file. */
struct Replacement {
	std::string path;     /* path of the portable file */
	std::string native;   /* path of the replacement */
	std::string text;
};

class Unit {
public:
	CXTranslationUnit handle = nullptr;

	~Unit()
	{
		if (handle)
			clang().disposeTranslationUnit(handle);
		if (index)
			clang().disposeIndex(index);
	}

	bool open(const ParseOptions& options, const std::vector<Replacement>& replacements)
	{
		std::vector<std::string> args = { "-target", "spir64", "-cl-no-stdinc" };
		/* Disabling optional features removes double and mutable
		   program-scope data. Structs copy between address spaces
		   through the generic one, which also replaces __private
		   (builtins.h). */
		args.insert(args.end(), { "-x", "clcpp", "-cl-std=clc++2021",
			"-Xclang", "-cl-ext=-all,+__opencl_c_generic_address_space" });
		args.insert(args.end(), { "-include", options.prelude });
		for (const std::string& define : options.defines)
			args.push_back("-D" + define);
		for (const std::string& dir : options.include_dirs)
			args.push_back("-I" + dir);
		for (const Replacement& r : replacements)
			args.push_back("-I" + fs::path(r.native).parent_path().string());

		std::vector<const char*> argv;
		for (const std::string& arg : args)
			argv.push_back(arg.c_str());
		std::vector<CXUnsavedFile> unsaved;
		for (const Replacement& r : replacements)
			unsaved.push_back({ r.path.c_str(), r.text.data(), (unsigned long)r.text.size() });

		/* KeepGoing: native replacements may include target headers that
		   Clang cannot find. */
		index = clang().createIndex(0, 0);
		const CXErrorCode error = clang().parseTranslationUnit2(index, options.input.c_str(),
			argv.data(), (int)argv.size(), unsaved.data(), (unsigned)unsaved.size(),
			CXTranslationUnit_DetailedPreprocessingRecord | CXTranslationUnit_KeepGoing, &handle);
		if (error == CXError_Success)
			return true;
		fprintf(stderr, "kernel_tool: Clang could not read %s\n", options.input.c_str());
		return false;
	}

private:
	CXIndex index = nullptr;
};

std::string read_file(const std::string& path)
{
	std::ifstream file(path, std::ios::binary);
	std::ostringstream ss;
	ss << file.rdbuf();
	return ss.str();
}

/* Collects the files of a translation unit and their include directives. */
class FileTable {
public:
	FileTable(Source& source, std::vector<File>& files) : m_source(source), m_files(files) {}

	int index_of(CXFile file)
	{
		if (!file)
			return -1;
		const auto known = m_indices.find(file);
		if (known != m_indices.end())
			return known->second;
		const std::string path = to_string(clang().getFileName(file));
		for (size_t i = 0; i < m_files.size(); ++i)
			if (m_files[i].path == path)
				return m_indices[file] = (int)i;
		File entry;
		entry.path = path;
		size_t size = 0;
		if (const char* text = clang().getFileContents(m_source.unit(), file, &size))
			entry.text.assign(text, size);
		entry.guarded = clang().isFileMultipleIncludeGuarded(m_source.unit(), file) != 0;
		const TokenRange tokens = m_source.tokens(file);
		for (size_t i = 0; i + 2 < tokens.size(); ++i)
			if (tokens[i].text == "#" && tokens[i + 1].text == "pragma" && tokens[i + 2].text == "once")
				entry.includes.push_back({ tokens[i].begin, tokens[i + 2].end, -1, "" });
		m_files.push_back(entry);
		return m_indices[file] = (int)m_files.size() - 1;
	}

	void add_includes(const std::string& input, const std::string& prelude)
	{
		File source;
		source.path = input;
		source.text = read_file(input);
		m_files.push_back(source);
		for_each_child(clang().getTranslationUnitCursor(m_source.unit()), [&](CXCursor cursor) {
			if (clang().getCursorKind(cursor) != CXCursor_InclusionDirective)
				return;
			CXFile target = clang().getIncludedFile(cursor);
			const CXSourceRange extent = clang().getCursorExtent(cursor);
			const Position begin = position_of(clang().getRangeStart(extent));
			if (!target || !begin.file ||
			    to_string(clang().getFileName(target)) == prelude)
				return;
			Include include;
			include.begin = begin.offset;
			include.end = position_of(clang().getRangeEnd(extent)).offset;
			include.name = to_string(clang().getCursorSpelling(cursor));
			include.file = index_of(target);
			/* directives repeat if a file is included twice */
			const int from = index_of(begin.file);
			std::vector<Include>& known = m_files[(size_t)from].includes;
			for (const Include& other : known)
				if (other.begin == include.begin)
					return;
			known.push_back(include);
		});
		for (File& file : m_files)
			std::sort(file.includes.begin(), file.includes.end(),
				[](const Include& a, const Include& b) { return a.begin < b.begin; });
	}

private:
	Source& m_source;
	std::vector<File>& m_files;
	std::unordered_map<CXFile, int> m_indices;
};

bool is_type_qualifier(std::string_view token)
{
	return token == "const" || token == "volatile" || token == "restrict" ||
	       is_address_space(token);
}

void append_word(std::string& text, std::string_view word)
{
	if (!text.empty())
		text += ' ';
	text += word;
}

/* Reads the kernels and shared structs of the source. */
class Reader {
public:
	Reader(Source& source, FileTable& files,
	       Program& program, Diagnostics& diagnostics)
		: m_source(source), m_files(files), m_program(program),
		  m_diagnostics(diagnostics) {}

	void read(CXCursor scope)
	{
		for_each_child(scope, [&](CXCursor cursor) {
			if (!m_source.contains(cursor))
				return;
			read_declarations(cursor);
			switch (clang().getCursorKind(cursor)) {
			case CXCursor_Namespace:
			case CXCursor_LinkageSpec:
				read(cursor);
				break;
			case CXCursor_FunctionDecl: {
				const std::string annotation = annotation_of(cursor);
				if (annotation == "husk.kernel" || annotation == "husk.kernel_rt")
					read_entry(cursor, annotation == "husk.kernel_rt");
				break;
			}
			default:
				break;
			}
		});
	}

	/* Finds swizzles and work-item queries by name, because their types
	   are unknown inside templates and macros. The names are reserved. */
	void read_reserved_names()
	{
		static const std::string_view ASSIGNMENTS[] = { "=", "+=", "-=", "*=", "/=" };
		for (size_t index = 0; index < m_program.files.size(); ++index) {
			const File& file = m_program.files[index];
			const TokenRange tokens =
				m_source.tokens(clang().getFile(m_source.unit(), file.path.c_str()));
			for (size_t i = 1; i < tokens.size(); ++i) {
				if (tokens[i].text == "barrier")
					note_barrier((int)index, tokens[i].begin);
				const std::string_view access = tokens[i - 1].text;
				if (is_work_item_query(tokens[i].text))
					m_program.work_item_queries.push_back(
						{ (int)index, tokens[i].begin, tokens[i].end });
				if ((access != "." && access != "->") || !is_swizzle(tokens[i].text))
					continue;
				size_t next = i + 1;
				while (next < tokens.size() && tokens[next].text == ")")
					next++;
				const bool assigned = next < tokens.size() &&
					std::find(std::begin(ASSIGNMENTS), std::end(ASSIGNMENTS),
						tokens[next].text) != std::end(ASSIGNMENTS);
				m_program.swizzles.push_back(
					{ { (int)index, tokens[i].begin, tokens[i].end }, assigned });
			}
		}
	}

private:
	/* A barrier in a shared function may belong to any kernel. */
	void note_barrier(int file, unsigned offset)
	{
		for (Entry& entry : m_program.entries) {
			if (entry.whole.file == file && offset >= entry.whole.begin && offset < entry.whole.end) {
				entry.has_barriers = true;
				return;
			}
		}
		for (Entry& entry : m_program.entries)
			entry.has_barriers = true;
	}

	void fail(CXCursor cursor, const std::string& message)
	{
		m_diagnostics.error(cursor, message);
	}

	/* Facts that targets other than C++ need. */
	void read_declarations(CXCursor cursor)
	{
		const CXCursorKind kind = clang().getCursorKind(cursor);
		if (kind == CXCursor_Namespace || kind == CXCursor_LinkageSpec)
			return;   /* read() visits the declarations inside */
		if ((kind == CXCursor_FunctionDecl || kind == CXCursor_FunctionTemplate) &&
		    annotation_of(cursor).compare(0, 11, "husk.kernel") != 0)
			m_program.functions.push_back(span_of(cursor));
		if (kind == CXCursor_StructDecl && clang().isCursorDefinition(cursor)) {
			CXFile file;
			const Span whole = span_of(cursor, &file);
			for_each_child(cursor, [&](CXCursor child) {
				if (clang().getCursorKind(child) == CXCursor_CXXMethod &&
				    clang().isCursorDefinition(child))
					read_method(child, cursor, file, whole);
			});
		}
		read_values(cursor);
	}

	void read_method(CXCursor cursor, CXCursor owner, CXFile file, const Span& in)
	{
		Method m;
		m.name = to_string(clang().getCursorSpelling(cursor));
		m.owner = to_string(clang().getCursorSpelling(owner));
		m.whole = span_of(cursor);
		m.is_const = clang().CXXMethod_isConst(cursor) != 0;
		m.after_struct = in.end;
		const TokenRange rest = m_source.tokens(file, in.end, in.end + 64);
		if (!rest.empty() && rest[0].text == ";")
			m.after_struct = rest[0].end;
		CXCursor body = clang().getNullCursor();
		for_each_child(cursor, [&](CXCursor child) {
			if (clang().getCursorKind(child) == CXCursor_CompoundStmt)
				body = child;
			if (clang().getCursorKind(child) == CXCursor_ParmDecl)
				m.takes_parameters = true;
		});
		m.body = span_of(body).begin;
		int depth = 0;
		for (const Token& token : m_source.tokens(file, m.whole.begin, m.body)) {
			if (token.text == "(" && depth++ == 0)
				m.parameters = token.end;
			if (token.text == ")" && --depth == 0)
				m.parameters_end = token.begin;
		}
		read_own_members(body, m);
		m_program.methods.push_back(m);
	}

	void read_own_members(CXCursor scope, Method& m)
	{
		for_each_child(scope, [&](CXCursor cursor) {
			if (clang().getCursorKind(cursor) == CXCursor_MemberRefExpr) {
				bool has_object = false;
				for_each_child(cursor, [&](CXCursor child) {
					has_object = has_object || span_of(child).begin < span_of(cursor).end;
				});
				if (!has_object) {
					/* in the arguments of a macro, where they are written */
					unsigned at = 0;
					clang().getFileLocation(clang().getCursorLocation(cursor), nullptr, nullptr,
						nullptr, &at);
					m.own_members.push_back(at);
				}
			}
			read_own_members(cursor, m);
		});
	}

	void read_values(CXCursor scope)
	{
		if (clang().getCursorKind(scope) == CXCursor_VarDecl) {
			CXFile file;
			const Span whole = span_of(scope, &file);
			const CXType type = clang().getCursorType(scope);
			for (const Token& token : m_source.tokens(file, whole.begin, whole.end)) {
				if (token.text == "=" || token.text == "(")
					break;
				if (token.text == "auto")
					m_program.autos.push_back({ { whole.file, token.begin, token.end },
						to_string(clang().getTypeSpelling(clang().getUnqualifiedType(type))) });
			}
		}
		if (clang().getCursorKind(scope) == CXCursor_EnumConstantDecl) {
			Span at = span_of(scope);
			const std::string name = to_string(clang().getCursorSpelling(scope));
			if (at.end - at.begin > name.size()) {
				at.end = at.begin + (unsigned)name.size();
				m_program.enumerators.push_back({ at, clang().getEnumConstantDeclValue(scope) });
			}
		}
		for_each_child(scope, [&](CXCursor child) { read_values(child); });
	}

	/* Returns the position of a declaration in its file. */
	Span span_of(CXCursor cursor, CXFile* file = nullptr)
	{
		const CXSourceRange extent = clang().getCursorExtent(cursor);
		const Position begin = position_of(clang().getRangeStart(extent));
		const Position end = position_of(clang().getRangeEnd(extent));
		if (file)
			*file = begin.file;
		return { m_files.index_of(begin.file), begin.offset, end.offset };
	}

	void read_entry(CXCursor function, bool traces_rays)
	{
		Entry entry;
		entry.name = to_string(clang().getCursorSpelling(function));
		entry.traces_rays = traces_rays;
		CXFile file;
		entry.whole = span_of(function, &file);
		entry.line = position_of(clang().getCursorLocation(function)).line;

		if (clang().getCursorKind(clang().getCursorSemanticParent(function)) !=
		    CXCursor_TranslationUnit)
			return fail(function, "kernel '" + entry.name + "' must be at file scope");

		CXCursor body = clang().getNullCursor();
		for_each_child(function, [&](CXCursor child) {
			if (clang().getCursorKind(child) == CXCursor_CompoundStmt) {
				entry.defined = true;
				body = child;
			}
		});
		const unsigned signature_end = entry.defined ? span_of(body).begin : entry.whole.end;
		if (entry.defined)
			entry.body = signature_end + 1;

		const TokenRange tokens = m_source.tokens(file, entry.whole.begin, signature_end);
		if (tokens.empty() || tokens[0].text.compare(0, 8, "__kernel") != 0)
			return fail(function, "kernel '" + entry.name +
				"' is declared by a macro; declare it directly");
		entry.keyword = { entry.whole.file, tokens[0].begin, tokens[0].end };
		for (size_t i = 0; i + 1 < tokens.size(); ++i) {
			if (tokens[i].text != entry.name || tokens[i + 1].text != "(")
				continue;
			size_t close = i + 1;
			for (int depth = 0; close < tokens.size(); ++close) {
				depth += tokens[close].text == "(";
				depth -= tokens[close].text == ")";
				if (depth == 0)
					break;
			}
			entry.parameter_list = { entry.whole.file, tokens[i + 1].end, tokens[close].begin };
			break;
		}

		for_each_child(function, [&](CXCursor child) {
			if (clang().getCursorKind(child) == CXCursor_ParmDecl)
				read_parameter(child, file, entry);
		});
		if (entry.defined) {
			for (const Entry& other : m_program.entries)
				if (other.defined && other.name == entry.name)
					return fail(function, "kernel '" + entry.name + "' is defined twice");
			read_locals(body);
		}
		m_program.entries.push_back(entry);
	}

	void read_parameter(CXCursor cursor, CXFile file, Entry& entry)
	{
		Parameter p;
		p.name = to_string(clang().getCursorSpelling(cursor));
		if (p.name.empty())
			return fail(cursor, "kernel parameters need a name");

		const Span span = span_of(cursor);
		for (const Token& token : m_source.tokens(file, span.begin, span.end)) {
			append_word(p.declaration, token.text);
			if (!is_type_qualifier(token.text) && token.text != p.name && token.text != "*")
				append_word(p.type, token.text);
		}

		CXType type = clang().getCanonicalType(clang().getCursorType(cursor));
		if (type.kind == CXType_Pointer) {
			p.is_buffer = true;
			type = clang().getPointeeType(type);
			p.space = (AddressSpace)clang().getAddressSpace(type);
		} else if (type.kind == CXType_LValueReference) {
			return fail(cursor, "kernel parameter '" + p.name + "' is a reference; use a pointer");
		}
		if (p.space == AddressSpace::LOCAL)
			return fail(cursor, "kernel parameter '" + p.name + "' is __local; "
				"declare a fixed-size __local array in the body");
		p.is_const = clang().isConstQualifiedType(type) != 0;
		const long long size = clang().Type_getSizeOf(type);
		const long long align = clang().Type_getAlignOf(type);
		p.size = size > 0 ? (size_t)size : 0;
		p.align = align > 0 ? (size_t)align : 1;
		read_record(type);
		entry.parameters.push_back(p);
	}

	void read_record(CXType type)
	{
		const CXCursor declaration = clang().getTypeDeclaration(type);
		const CXCursorKind kind = clang().getCursorKind(declaration);
		if ((kind != CXCursor_StructDecl && kind != CXCursor_ClassDecl) ||
		    !m_source.contains(declaration) || clang().Type_getSizeOf(type) <= 0)
			return;
		Record record;
		record.name = to_string(clang().getTypeSpelling(clang().getCursorType(declaration)));
		for (const Record& other : m_program.records)
			if (other.name == record.name)
				return;
		record.at = span_of(declaration);
		record.size = (size_t)clang().Type_getSizeOf(type);
		record.align = (size_t)clang().Type_getAlignOf(type);
		for_each_child(declaration, [&](CXCursor child) {
			if (clang().getCursorKind(child) != CXCursor_FieldDecl)
				return;
			const CXType field = clang().getCursorType(child);
			const long long size = clang().Type_getSizeOf(field);
			record.fields.push_back({ to_string(clang().getCursorSpelling(child)),
				to_string(clang().getTypeSpelling(field)),
				(size_t)clang().Cursor_getOffsetOfField(child) / 8,
				size > 0 ? (size_t)size : 0 });
		});
		m_program.records.push_back(record);
	}

	/* Finds __local declarations. A declaration of several variables is
	   one span. */
	void read_locals(CXCursor scope)
	{
		for_each_child(scope, [&](CXCursor cursor) {
			if (clang().getCursorKind(cursor) != CXCursor_DeclStmt)
				return read_locals(cursor);
			bool local = false;
			for_each_child(cursor, [&](CXCursor child) {
				local = local || (clang().getCursorKind(child) == CXCursor_VarDecl &&
					clang().getAddressSpace(clang().getCursorType(child)) ==
						(unsigned)AddressSpace::LOCAL);
			});
			if (local)
				m_program.local_variables.push_back(span_of(cursor));
		});
	}

	Source& m_source;
	FileTable& m_files;
	Program& m_program;
	Diagnostics& m_diagnostics;
};

/* Finds native replacements for the files included so far. */
std::vector<Replacement> find_replacements(const ParseOptions& options,
                                           const std::vector<File>& files)
{
	std::vector<Replacement> out;
	for (const File& file : files) {
		for (const Include& include : file.includes) {
			if (include.file < 0)
				continue;
			for (const std::string& root : options.native_dirs) {
				const std::string native = root + "/" + include.name;
				if (!fs::exists(native))
					continue;
				const std::string& path = files[(size_t)include.file].path;
				const bool known = std::any_of(out.begin(), out.end(),
					[&](const Replacement& r) { return r.path == path; });
				if (!known)
					out.push_back({ path, native, read_file(native) });
				break;
			}
		}
	}
	return out;
}

/* Rebuilds the file table with native replacements. Only the
   preprocessor result is used, because replacements are written in the
   target's own language. */
bool apply_native_includes(const ParseOptions& options, Program& program)
{
	std::vector<Replacement> replacements = find_replacements(options, program.files);
	if (replacements.empty())
		return true;

	std::vector<File> files;
	for (;;) {
		Unit unit;
		if (!unit.open(options, replacements))
			return false;
		files.clear();
		Source source(unit.handle, options.prelude);
		FileTable(source, files).add_includes(options.input, options.prelude);
		/* replacements may include files that also have replacements */
		std::vector<Replacement> more = find_replacements(options, files);
		if (more.size() <= replacements.size())
			break;
		replacements = more;
	}
	for (File& file : files) {
		for (const Replacement& r : replacements) {
			if (file.path != r.path)
				continue;
			file.path = r.native;
			file.native = true;
		}
	}

	/* positions refer to the portable file table; remap them by path */
	const std::vector<File> portable = program.files;
	const auto carried = [&](Span& span) {
		for (size_t i = 0; i < files.size(); ++i) {
			if (files[i].path == portable[(size_t)span.file].path) {
				span.file = (int)i;
				return true;
			}
		}
		return false;
	};
	bool ok = true;
	const auto carry = [&](Span& span, const std::string& what) {
		if (carried(span))
			return;
		fprintf(stderr, "%s: error: %s is in a file that the target replaces\n",
			portable[(size_t)span.file].path.c_str(), what.c_str());
		ok = false;
	};
	for (Entry& entry : program.entries) {
		carry(entry.whole, "kernel '" + entry.name + "'");
		entry.keyword.file = entry.parameter_list.file = entry.whole.file;
	}
	for (Span& span : program.local_variables)
		carry(span, "a __local variable");
	std::vector<Swizzle> swizzles;
	for (Swizzle& swizzle : program.swizzles)
		if (carried(swizzle.name))
			swizzles.push_back(swizzle);
	program.swizzles = swizzles;
	std::vector<Span> queries;
	for (Span& query : program.work_item_queries)
		if (carried(query))
			queries.push_back(query);
	program.work_item_queries = queries;
	const auto keep = [&](auto& items, auto span) {
		items.erase(std::remove_if(items.begin(), items.end(),
			[&](auto& item) { return !carried(span(item)); }), items.end());
	};
	keep(program.methods, [](Method& m) -> Span& { return m.whole; });
	keep(program.enumerators, [](Enumerator& e) -> Span& { return e.name; });
	keep(program.autos, [](AutoType& a) -> Span& { return a.word; });
	keep(program.functions, [](Span& s) -> Span& { return s; });
	for (Record& record : program.records)
		if (!carried(record.at))   /* the target has its own version */
			record.at = { 0, 0, 0 };
	program.files = files;
	return ok;
}

} /* anonymous namespace */

bool parse(const ParseOptions& options, Program& program)
{
	if (!load_clang())
		return false;
	if (!fs::exists(options.input)) {
		fprintf(stderr, "kernel_tool: cannot read %s\n", options.input.c_str());
		return false;
	}
	Diagnostics diagnostics;
	{
		Unit unit;
		if (!unit.open(options, {}))
			return false;
		diagnostics.add_from(unit.handle);
		Source source(unit.handle, options.prelude);
		check_rules(source, diagnostics);
		if (diagnostics.errors())
			return false;
		FileTable files(source, program.files);
		files.add_includes(options.input, options.prelude);
		Reader reader(source, files, program, diagnostics);
		reader.read(clang().getTranslationUnitCursor(unit.handle));
		reader.read_reserved_names();
	}
	return !diagnostics.errors() && apply_native_includes(options, program);
}

} } /* namespace husk::frontend */
