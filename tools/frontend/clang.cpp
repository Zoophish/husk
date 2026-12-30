#include "clang.h"
#include "../../src/platform.h"

#include <algorithm>
#include <cstdio>

namespace husk { namespace frontend {

static ClangApi g_clang;

static bool load()
{
	void* library = platform::load_library(HUSK_LIBCLANG_PATH);
	if (!library) {
		fprintf(stderr, "kernel_tool: cannot load libclang from %s\n", HUSK_LIBCLANG_PATH);
		return false;
	}
	bool ok = true;
#define HUSK_CLANG_LOAD(name) \
	*(void**)&g_clang.name = platform::library_symbol(library, "clang_" #name); \
	if (!g_clang.name) { \
		fprintf(stderr, "kernel_tool: %s has no clang_" #name "\n", HUSK_LIBCLANG_PATH); \
		ok = false; \
	}
	HUSK_CLANG_FUNCTIONS(HUSK_CLANG_LOAD)
#undef HUSK_CLANG_LOAD
	return ok;
}

bool load_clang()
{
	static const bool loaded = load();
	return loaded;
}

const ClangApi& clang()
{
	return g_clang;
}

std::string to_string(CXString string)
{
	const char* text = clang().getCString(string);
	const std::string out = text ? text : "";
	clang().disposeString(string);
	return out;
}

Position position_of(CXSourceLocation location)
{
	Position p;
	clang().getExpansionLocation(location, &p.file, &p.line, &p.column, &p.offset);
	return p;
}

Source::Source(CXTranslationUnit unit, const std::string& prelude)
	: m_unit(unit), m_prelude(clang().getFile(unit, prelude.c_str())) {}

bool Source::contains(CXCursor cursor) const
{
	const CXFile file = position_of(clang().getCursorLocation(cursor)).file;
	return file && !clang().File_isEqual(file, m_prelude);
}

const std::vector<Token>& Source::all(CXFile file)
{
	const auto added = m_tokens.emplace(file, std::vector<Token>());
	std::vector<Token>& out = added.first->second;
	size_t size = 0;
	const char* text = added.second && file ? clang().getFileContents(m_unit, file, &size) : nullptr;
	if (!text)
		return out;

	const CXSourceRange range = clang().getRange(
		clang().getLocationForOffset(m_unit, file, 0),
		clang().getLocationForOffset(m_unit, file, (unsigned)size));
	CXToken* tokens = nullptr;
	unsigned count = 0;
	clang().tokenize(m_unit, range, &tokens, &count);
	out.reserve(count);
	for (unsigned i = 0; i < count; ++i) {
		const CXTokenKind kind = clang().getTokenKind(tokens[i]);
		if (kind == CXToken_Comment)
			continue;
		const CXSourceRange extent = clang().getTokenExtent(m_unit, tokens[i]);
		const unsigned begin = position_of(clang().getRangeStart(extent)).offset;
		const unsigned end = position_of(clang().getRangeEnd(extent)).offset;
		out.push_back({ std::string_view(text + begin, end - begin), begin, end, kind });
	}
	clang().disposeTokens(m_unit, tokens, count);
	return out;
}

TokenRange Source::tokens(CXFile file, unsigned begin, unsigned end)
{
	const std::vector<Token>& tokens = all(file);
	const auto starts_before = [](const Token& token, unsigned offset) { return token.begin < offset; };
	const auto first = std::lower_bound(tokens.begin(), tokens.end(), begin, starts_before);
	const auto last = std::lower_bound(first, tokens.end(), end, starts_before);
	return { tokens.data() + (first - tokens.begin()), tokens.data() + (last - tokens.begin()) };
}

TokenRange Source::tokens(CXFile file)
{
	const std::vector<Token>& tokens = all(file);
	return { tokens.data(), tokens.data() + tokens.size() };
}

} } /* namespace husk::frontend */
