#include "emit.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string_view>

namespace husk { namespace frontend {

/* ISPC is close to C. It has overloads, references, function templates
   and short vectors, but no member functions, namespaces, auto or
   assignment to swizzles. This file rewrites those. Everything else
   passes through, and ISPC reports what it does not support at the
   original line.

   Data in buffers is uniform, and values in a kernel are varying: one
   per item, several items at a time. */

namespace {

struct Word {
	std::string_view text;
	unsigned begin;
	unsigned end;
};

/* Splits a file into names, numbers and punctuation. Skips comments. */
std::vector<Word> words_in(const std::string& s)
{
	static const std::string_view LONG[] = {
		"->", "::", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "==", "!=", "<=", ">=", "&&", "||",
		"++", "--" };
	std::vector<Word> out;
	const auto part_of_name = [](char c) { return isalnum((unsigned char)c) || c == '_'; };
	for (size_t i = 0; i < s.size(); ) {
		size_t end = i + 1;
		if (isspace((unsigned char)s[i]) || s[i] == '\\') {
			i++;
			continue;
		}
		if (s.compare(i, 2, "//") == 0) {
			i = std::min(s.find('\n', i), s.size());
			continue;
		}
		if (s.compare(i, 2, "/*") == 0) {
			i = s.find("*/", i);
			i = i == std::string::npos ? s.size() : i + 2;
			continue;
		}
		if (s[i] == '"') {
			while (end < s.size() && s[end] != '"')
				end += s[end] == '\\' ? 2 : 1;
			end++;
		} else if (isdigit((unsigned char)s[i]) ||
		           (s[i] == '.' && end < s.size() && isdigit((unsigned char)s[end]))) {
			while (end < s.size() && (part_of_name(s[end]) || s[end] == '.' ||
			       ((s[end] == '+' || s[end] == '-') && strchr("eEpP", s[end - 1]))))
				end++;
		} else if (part_of_name(s[i])) {
			while (end < s.size() && part_of_name(s[end]))
				end++;
		} else {
			for (std::string_view op : LONG)
				if (s.compare(i, op.size(), op) == 0)
					end = i + op.size();
		}
		end = std::min(end, s.size());
		out.push_back({ std::string_view(s).substr(i, end - i), (unsigned)i, (unsigned)end });
		i = end;
	}
	return out;
}

/* The text of [begin, end) with the edits inside it applied. */
std::string apply(const std::string& text, std::vector<Edit> edits, unsigned begin, unsigned end)
{
	std::stable_sort(edits.begin(), edits.end(), [](const Edit& a, const Edit& b) {
		return a.at.begin != b.at.begin ? a.at.begin < b.at.begin : a.at.end < b.at.end; });
	std::string out;
	for (const Edit& edit : edits) {
		out.append(text, begin, edit.at.begin - begin);
		out += edit.text;
		begin = edit.at.end;
	}
	return out.append(text, begin, end - begin);
}

/* Names that are free in kernels but reserved in ISPC get a suffix. */
bool is_reserved(std::string_view name)
{
	static const std::string_view RESERVED[] = {
		"in", "task", "sync", "launch", "soa", "print", "export", "uniform", "varying", "unmasked",
		"foreach", "programIndex", "programCount", "delete", "new" };
	return std::find(std::begin(RESERVED), std::end(RESERVED), name) != std::end(RESERVED);
}

std::string renamed(std::string_view name)
{
	return std::string(name) + (is_reserved(name) ? "_" : "");
}

class FileRewriter {
public:
	FileRewriter(const Program& program, int file)
		: m_program(program), m_file(file), m_text(program.files[(size_t)file].text),
		  m_words(words_in(m_text))
	{
		for (const Method& method : program.methods)
			m_methods.insert(method.name);
		find_namespaces();
	}

	std::vector<Edit> run()
	{
		/* later words first: of two insertions at one place, the outer
		   call belongs in front */
		for (size_t i = m_words.size(); i-- > 0; )
			rewrite(i);
		for (size_t i = 0; i < m_words.size(); ++i)
			split_declaration(i);
		for (const AutoType& type : m_program.autos)
			if (type.word.file == m_file)
				replace(type.word.begin, type.word.end, spelled(type.type));
		for (const Span& function : m_program.functions)
			if (function.file == m_file)
				declare_static(function);
		move_methods();
		return m_edits;
	}

private:
	const Program& m_program;
	const int m_file;
	const std::string& m_text;
	const std::vector<Word> m_words;
	std::set<std::string, std::less<>> m_methods;
	std::set<std::string, std::less<>> m_namespaces;
	std::set<size_t> m_namespace_braces;
	std::vector<Edit> m_edits;

	std::string_view word(size_t i) const { return i < m_words.size() ? m_words[i].text : ""; }
	std::string_view before(size_t i) const { return i > 0 ? m_words[i - 1].text : ""; }

	void replace(unsigned begin, unsigned end, const std::string& text)
	{
		m_edits.push_back({ { m_file, begin, end }, text });
	}
	void insert(unsigned at, const std::string& text) { replace(at, at, text); }

	size_t closing(size_t open) const
	{
		int depth = 0;
		for (size_t i = open; i < m_words.size(); ++i) {
			const std::string_view w = m_words[i].text;
			depth += w == "(" || w == "[" || w == "{";
			depth -= w == ")" || w == "]" || w == "}";
			if (depth == 0)
				return i;
		}
		return m_words.size() - 1;
	}

	size_t opening(size_t close) const
	{
		int depth = 0;
		for (size_t i = close; ; --i) {
			const std::string_view w = m_words[i].text;
			depth += w == ")" || w == "]" || w == "}";
			depth -= w == "(" || w == "[" || w == "{";
			if (depth == 0 || i == 0)
				return i;
		}
	}

	static bool is_name(std::string_view w)
	{
		return !w.empty() && (isalpha((unsigned char)w[0]) || w[0] == '_') && w != "return" &&
			w != "if" && w != "while" && w != "for" && w != "switch";
	}

	/* The first word of the postfix expression that ends at i, such as
	   a.b[2].c(d). */
	size_t start_of_object(size_t i) const
	{
		if (m_words[i].text == "]") {
			const size_t open = opening(i);
			return open > 0 ? start_of_object(open - 1) : 0;
		}
		if (m_words[i].text == ")") {
			i = opening(i);
			if (i == 0 || !is_name(before(i)))
				return i;
			i--;
		}
		if (before(i) == "." || before(i) == "->")
			return start_of_object(i - 2);
		if (before(i) == "::")
			return i > 1 && is_name(before(i - 1)) ? i - 2 : i - 1;
		return i;
	}

	void find_namespaces()
	{
		for (size_t i = 0; i + 2 < m_words.size(); ++i) {
			if (word(i) != "namespace" || word(i + 2) != "{")
				continue;
			m_namespaces.insert(std::string(word(i + 1)));
			m_namespace_braces.insert(i + 2);
			m_namespace_braces.insert(closing(i + 2));
		}
	}

	/* also_inside: a kind of bracket that does not count, for initialisers */
	bool at_file_scope(size_t i, char also_inside = 0) const
	{
		int depth = 0;
		bool initialiser = false;
		for (size_t k = 0; k < i; ++k) {
			const std::string_view w = m_words[k].text;
			if (m_namespace_braces.count(k))
				continue;
			if (depth == 0)
				initialiser = w == "=" || (initialiser && w != ";");
			if (also_inside == '{' && initialiser && (w == "{" || w == "}"))
				continue;
			depth += w == "{" || w == "(";
			depth -= w == "}" || w == ")";
		}
		return depth == 0 && (also_inside == 0 || initialiser);
	}

	/* Whether a position is on a preprocessor line other than #define. */
	bool in_directive(unsigned at) const
	{
		size_t begin = m_text.rfind('\n', at);
		begin = begin == std::string::npos ? 0 : begin + 1;
		const size_t first = m_text.find_first_not_of(" \t", begin);
		return m_text[first] == '#' && m_text.compare(first, 7, "#define") != 0;
	}

	void rewrite(size_t i)
	{
		const Word& w = m_words[i];
		const bool member = before(i) == "." || before(i) == "->";
		if (member && word(i + 1) == "(" && m_methods.count(w.text))
			return rewrite_call(i);
		if (member && is_multiple_swizzle(w.text) && is_assignment(word(i + 1)))
			return rewrite_assignment(i);
		/* f(x).y needs parentheses round the call */
		if (member && i > 1 && word(i - 2) == ")" && is_name(before(opening(i - 2)))) {
			insert(m_words[start_of_object(i - 2)].begin, "(");
			insert(m_words[i - 1].begin, ")");
		}
		if (is_reserved(w.text) && !in_directive(w.begin))
			return replace(w.begin, w.end, renamed(w.text));
		if (m_namespace_braces.count(i))
			return replace(w.begin, w.end, "");
		if (w.text == "namespace" && m_namespace_braces.count(i + 2))
			return replace(w.begin, m_words[i + 1].end, "");
		if (w.text == "using") {
			while (word(i) != ";" && i + 1 < m_words.size())
				i++;
			return replace(w.begin, m_words[i].end, "");
		}
		if (w.text == "::") {
			const bool named = i > 0 && m_namespaces.count(before(i));
			return replace(named ? m_words[i - 1].begin : w.begin, w.end, "");
		}
		/* float(x) is a cast, which ISPC writes as in C */
		if ((w.text == "float" || w.text == "int" || w.text == "uint" || w.text == "bool") &&
		    word(i + 1) == "(" && before(i) != "define")
			return replace(w.begin, w.end, "(" + std::string(w.text) + ")");
		if (w.text == "__constant" && at_file_scope(i))
			return replace(w.begin, w.end, before(i) == "static" ? "const uniform" : "static const uniform");
		if (w.text == "const" && before(i) == "static" && word(i + 1) != "uniform")
			return replace(w.begin, w.end, "const uniform");
		if ((w.text == "__global" || w.text == "__constant") && word(i + 1) == "const")
			return replace(w.begin, m_words[i + 1].end, "const uniform");
		if (w.text == "*" && word(i + 1) == "(" && !is_operand(before(i)))
			parenthesise_cast(i);
		if (is_vector(w.text) && word(i + 1) == "(" && at_file_scope(i, '{') && !in_define(w.begin))
			return rewrite_constant(i);
		for (const Enumerator& e : m_program.enumerators)
			if (e.name.file == m_file && e.name.begin == w.begin)
				return rewrite_enumerator(i, e.value);
		if (w.text == "constexpr")
			rewrite_constexpr(i);
	}

	static bool is_vector(std::string_view w)
	{
		return w == "float2" || w == "float3" || w == "float4" || w == "int2" || w == "int3" ||
			w == "int4" || w == "uint2" || w == "uint3" || w == "uint4";
	}

	/* Whether a word ends an operand, so that a * behind it multiplies. */
	static bool is_operand(std::string_view w)
	{
		return is_name(w) || w == ")" || w == "]" || (!w.empty() && isdigit((unsigned char)w[0]));
	}

	bool in_define(unsigned at) const
	{
		size_t begin = m_text.rfind('\n', at);
		begin = begin == std::string::npos ? 0 : begin + 1;
		return m_text.compare(m_text.find_first_not_of(" \t", begin), 7, "#define") == 0;
	}

	/* The last word of the postfix expression that starts at i. */
	size_t end_of_object(size_t i) const
	{
		if (word(i) == "(")
			i = closing(i);
		for (;;) {
			if (word(i + 1) == "(" || word(i + 1) == "[")
				i = closing(i + 1);
			else if (word(i + 1) == "." || word(i + 1) == "->")
				i += 2;
			else
				return i;
		}
	}

	/* *(T*)p becomes *((T*)p). */
	void parenthesise_cast(size_t i)
	{
		const size_t close = closing(i + 1);
		if (before(close) != "*")
			return;
		insert(m_words[i + 1].begin, "(");
		insert(m_words[end_of_object(close + 1)].end, ")");
	}

	/* Constants at file scope need an initialiser list, not a call. */
	void rewrite_constant(size_t i)
	{
		const size_t open = i + 1, close = closing(open);
		int components = 1;
		for (size_t k = open + 1; k < close; ++k) {
			if (word(k) == "(")
				k = closing(k);
			components += word(k) == ",";
		}
		std::string end = "}";
		if (components == 1)   /* one value for every component */
			for (int k = 1; k < m_words[i].text.back() - '0'; ++k)
				end = ", " + m_text.substr(m_words[open].end, m_words[close].begin - m_words[open].end) + end;
		replace(m_words[i].begin, m_words[open].end, "{");
		replace(m_words[close].begin, m_words[close].end, end);
	}

	/* An enumerator cannot refer to others of the same enum. */
	void rewrite_enumerator(size_t i, long long value)
	{
		size_t end = i + 1;
		while (word(end) != "," && word(end) != "}")
			end = word(end) == "(" ? closing(end) + 1 : end + 1;
		replace(m_words[i].end, m_words[end].begin, " = " + std::to_string(value));
		m_edits.erase(std::remove_if(m_edits.begin(), m_edits.end() - 1, [&](const Edit& edit) {
			return edit.at.begin >= m_words[i].end && edit.at.end <= m_words[end].begin; }), m_edits.end() - 1);
	}

	/* In ISPC, a variable cannot use another from the same declaration, so
	   const float a = x, b = a; becomes two. */
	void split_declaration(size_t i)
	{
		const std::string_view previous = before(i);
		if (i == 0 || (previous != ";" && previous != "{" && previous != "}"))
			return;
		size_t type = i;
		while (word(type) == "const" || word(type) == "static" || word(type) == "__private")
			type++;
		const std::string_view after = word(type + 2);
		if (!is_name(word(type)) || !is_name(word(type + 1)) || (after != "=" && after != "," && after != "["))
			return;
		std::vector<size_t> commas;
		bool initialised = false;
		size_t k = type + 2;
		while (k < m_words.size() && word(k) != ";") {
			if (word(k) == ",")
				commas.push_back(k);
			initialised = initialised || word(k) == "=";
			k = word(k) == "(" || word(k) == "[" || word(k) == "{" ? closing(k) + 1 : k + 1;
		}
		if (!initialised)
			return;
		const std::string kind = m_text.substr(m_words[i].begin, m_words[type].end - m_words[i].begin);
		for (size_t comma : commas)
			replace(m_words[comma].begin, m_words[comma].end, "; " + kind);
	}

	void rewrite_constexpr(size_t i)
	{
		size_t k = i;
		while (k < m_words.size() && word(k) != "=" && word(k) != ";" && word(k) != "(" && word(k) != "{")
			k++;
		const bool function = word(k) == "(";
		replace(m_words[i].begin, m_words[i].end, function ? "" :
			at_file_scope(i) && before(i) != "static" ? "static const uniform" : "const uniform");
	}

	/* a.f(x) becomes f(a, x). */
	void rewrite_call(size_t i)
	{
		insert(m_words[start_of_object(i - 2)].begin,
			std::string(m_words[i].text) + (before(i) == "->" ? "(*" : "("));
		replace(m_words[i - 1].begin, m_words[i + 1].end, word(i + 2) == ")" ? "" : ", ");
	}

	static bool is_multiple_swizzle(std::string_view w)
	{
		return w.size() > 1 && w.find_first_not_of("xyzw") == std::string_view::npos;
	}
	static bool is_assignment(std::string_view w)
	{
		return w == "=" || w == "+=" || w == "-=" || w == "*=" || w == "/=";
	}

	/* v.xy = e becomes __husk_set_xy(v, e). */
	void rewrite_assignment(size_t i)
	{
		const std::string name(m_words[i].text), op(word(i + 1));
		const unsigned object = m_words[start_of_object(i - 2)].begin;
		size_t end = i + 2;
		while (end < m_words.size() && word(end) != ";" && word(end) != "," && word(end) != ")")
			end = word(end) == "(" || word(end) == "[" || word(end) == "{" ? closing(end) + 1 : end + 1;
		std::string value = ", (";
		if (op.size() > 1)
			value = ", " + m_text.substr(object, m_words[i].end - object) + " " + op[0] + " (";
		insert(object, "__husk_set_" + name + "(");
		replace(m_words[i - 1].begin, m_words[i + 1].end, value);
		insert(m_words[end].begin, "))");
	}

	/* Clang's spelling of a type, for ISPC. */
	static std::string spelled(std::string type)
	{
		for (const char* word : { "__private ", "const ", "__generic " })
			for (size_t at; (at = type.find(word)) != std::string::npos; )
				type.erase(at, strlen(word));
		return type;
	}

	/* Programs are linked into one application, so functions must not be
	   visible outside. Being inline lets ISPC see which pointers and
	   indices are the same for all items. */
	void declare_static(const Span& function)
	{
		for (size_t i = 0; i < m_words.size(); ++i) {
			if (m_words[i].begin < function.begin)
				continue;
			if (word(i) == "template")   /* after its parameters */
				while (word(i) != ">" && i + 1 < m_words.size())
					i++;
			const size_t first = word(i) == ">" ? i + 1 : i;
			bool is_static = false, is_inline = false;
			for (size_t k = first; k < m_words.size() && word(k) != "("; ++k) {
				is_static = is_static || word(k) == "static";
				is_inline = is_inline || word(k) == "inline" || word(k) == "__noinline";
			}
			if (first != i)
				is_static = true;   /* templates have no linkage of their own */
			insert(m_words[first].begin, std::string(is_static ? "" : "static ") + (is_inline ? "" : "inline "));
			return;
		}
	}

	/* Member functions become functions behind their struct. */
	void move_methods()
	{
		for (const Method& m : m_program.methods) {
			if (m.whole.file != m_file)
				continue;
			std::vector<Edit> inside, outside;
			for (const Edit& edit : m_edits)
				(edit.at.begin >= m.whole.begin && edit.at.end <= m.whole.end ? inside : outside).push_back(edit);
			m_edits = outside;

			inside.push_back({ { m_file, m.parameters_end + 1, m.body }, " " });
			for (size_t i = 0; i < m_words.size(); ++i) {
				const Word& w = m_words[i];
				if (w.begin < m.body || w.end > m.whole.end)
					continue;
				const bool own = before(i) != "." && before(i) != "->" && std::count(m.own_members.begin(), m.own_members.end(), w.begin) != 0;
				if (own && word(i + 1) == "(" && m_methods.count(w.text))
					inside.push_back({ { m_file, m_words[i + 1].end, m_words[i + 1].end },
						word(i + 2) == ")" ? "self" : "self, " });
				else if (own)
					inside.push_back({ { m_file, w.begin, w.begin }, "self." });
				else if (w.text == "this" && word(i + 1) == "->")
					inside.push_back({ { m_file, w.begin, m_words[i + 1].end }, "self." });
				else if (w.text == "this" && before(i) == "*")
					inside.push_back({ { m_file, m_words[i - 1].begin, w.end }, "self" });
			}
			replace(m.whole.begin, m.whole.end, "");
			const auto version = [&](const std::string& self) {
				std::vector<Edit> edits = inside;
				edits.push_back({ { m_file, m.parameters, m.parameters },
					self + (m.takes_parameters ? ", " : "") });
				insert(m.after_struct, "\nstatic inline " + apply(m_text, edits, m.whole.begin, m.whole.end));
			};
			if (m.is_const) {
				/* one for objects in buffers, which are never copied */
				version("const uniform " + m.owner + "& self");
				version("const " + m.owner + "& self");
			} else
				version(m.owner + "& self");
		}
	}
};

bool has_two_components(const std::string& type)
{
	return type == "float2" || type == "int2" || type == "uint2";
}

/* Size of a field in ISPC, where every vector takes 16 bytes. The
   alignment is the size of the vector or scalar. */
size_t ispc_size(const Field& field, size_t* align)
{
	const size_t bracket = field.type.find('[');
	std::string type = field.type.substr(0, bracket);
	while (!type.empty() && type.back() == ' ')
		type.pop_back();
	const bool vector = type.size() > 1 && type.back() >= '2' && type.back() <= '4' &&
		(type.compare(0, 5, "float") == 0 || type.compare(0, 3, "int") == 0 || type.compare(0, 4, "uint") == 0);
	size_t count = 1;
	for (size_t at = bracket; at != std::string::npos; at = field.type.find('[', at + 1))
		count *= (size_t)atoi(field.type.c_str() + at + 1);
	const size_t each = vector ? 16 : field.size / std::max<size_t>(count, 1);
	*align = vector ? 16 : std::min<size_t>(each, 8);
	/* a nested struct is checked by itself; take the offset Clang chose */
	if (!vector && each != 1 && each != 2 && each != 4 && each != 8)
		*align = 1;
	return each * count;
}

/* Empty if ISPC lays out the struct as Clang does, else the first field
   that differs. */
std::string misplaced_field(const Record& record)
{
	size_t offset = 0, largest = 1;
	for (const Field& field : record.fields) {
		size_t align = 1;
		const size_t size = ispc_size(field, &align);
		offset = align == 1 && field.size > 8 ? field.offset : (offset + align - 1) / align * align;
		if (offset != field.offset || size != field.size)
			return field.name;
		offset += size;
		largest = std::max(largest, align);
	}
	return "";
}

} /* anonymous namespace */

Translation emit_ispc(const Program& program, const EmitOptions& options)
{
	Translation t;
	for (size_t file = 0; file < program.files.size(); ++file) {
		if (program.files[file].native)
			continue;
		for (const Edit& edit : FileRewriter(program, (int)file).run()) {
			/* parameter lists of kernels are generated below */
			const bool replaced = std::any_of(program.entries.begin(), program.entries.end(),
				[&](const Entry& entry) {
					const Span& at = entry.defined ? entry.parameter_list : entry.whole;
					return at.file == edit.at.file && edit.at.begin >= at.begin && edit.at.end <= at.end;
				});
			if (!replaced)
				t.edits.push_back(edit);
		}
	}
	rewrite_keywords(program, "static inline", t);
	for (const Span& local : program.local_variables)
		t.errors.push_back({ local, "__local variables and barriers are not supported for ispc" });
	for (const Record& record : program.records) {
		const std::string field = misplaced_field(record);
		if (!field.empty())
			t.errors.push_back({ record.at, "ispc lays out '" + record.name + "' differently from '" + field +
				"' on; it stores vectors of two components in 16 bytes" });
	}

	std::string declarations, table;
	for (const Entry& entry : program.entries) {
		if (!entry.defined) {
			t.edits.push_back({ entry.whole, "" });
			continue;
		}
		std::string parameters, locals, arguments;
		int index = 0;
		const auto add = [&](const std::string& type, const std::string& parameter) {
			const std::string name = "a" + std::to_string(index);
			locals += "\tuniform " + type + " uniform " + name + " = *((uniform " + type +
				" uniform * uniform)args[" + std::to_string(index++) + "]);\n";
			parameters += parameter + ", ";
			arguments += name + ", ";
		};
		for (const Parameter& p : entry.parameters) {
			if (p.is_buffer && has_two_components(p.type))
				t.errors.push_back({ entry.whole, "buffer '" + p.name + "' has two components per element, "
					"which ispc pads to 16 bytes in memory; use a buffer of scalars" });
			const std::string pointer = (p.is_const ? "const " : "") + p.type + "*";
			if (p.is_buffer)
				add(pointer, "uniform " + pointer + " uniform " + renamed(p.name));
			else {
				const std::string name = "a" + std::to_string(index);
				const std::string from = "args[" + std::to_string(index++) + "]";
				if (has_two_components(p.type)) {   /* 8 bytes, where ispc would read 16 */
					const std::string scalar = p.type.substr(0, p.type.size() - 1);
					const std::string at = "((uniform " + scalar + "* uniform)" + from + ")";
					locals += "\tuniform " + p.type + " " + name + " = { " + at + "[0], " + at + "[1] };\n";
				} else
					locals += "\tuniform " + p.type + " " + name + " = *((uniform " + p.type +
						"* uniform)" + from + ");\n";
				parameters += (p.is_const ? "const uniform " : "") + p.type + " " + renamed(p.name) + ", ";
				arguments += name + ", ";
			}
		}
		if (options.profile)
			add("uint*", "uniform uint* uniform __husk_prof");
		t.edits.push_back({ entry.parameter_list, parameters +
			"const uniform __husk_item* uniform __first, const uint __x" });

		const std::string symbol = "husk_ispc_" + options.program + "_" + entry.name;
		t.epilogue += "export void " + symbol + "(void* uniform item, uniform uint32 count, "
			"void* uniform args[])\n{\n"
			"\tconst uniform __husk_item* uniform first = (const uniform __husk_item* uniform)item;\n" + locals +
			"\tconst uniform int begin = first->global_id[0];\n"
			"\tforeach (x = begin ... begin + (uniform int)count)\n\t\t" +
			entry.name + "(" + arguments + "first, (uint)x);\n}\n";
		declarations += "extern \"C\" void " + symbol +
			"(husk::native::Item* item, uint32_t count, const void* const* args);\n";
		table += "\t{ \"" + entry.name + "\", " + symbol + ", false },\n";
	}
	t.table = declarations + "static const husk::native::Entry entries[] = {\n" + table +
		"\t{ nullptr, nullptr, false }\n};\n"
		"extern \"C\" const husk::NativeProgram husk_ispc_program_" + options.program +
		" = { entries,\nR\"husk(" + kernel_args(program) + ")husk\" };\n";
	return t;
}

} } /* namespace husk::frontend */
