#pragma once
/* Loads libclang at run time and wraps the parts of its C interface that
   the kernel tool uses. */

#include <clang-c/Index.h>

#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace husk { namespace frontend {

/* The libclang functions that the kernel tool uses. */
#define HUSK_CLANG_FUNCTIONS(X) \
	X(createIndex) X(disposeIndex) \
	X(parseTranslationUnit2) X(disposeTranslationUnit) \
	X(getTranslationUnitCursor) X(visitChildren) \
	X(getNumDiagnostics) X(getDiagnostic) X(disposeDiagnostic) \
	X(getDiagnosticSeverity) X(getDiagnosticSpelling) X(getDiagnosticLocation) \
	X(getCString) X(disposeString) \
	X(getCursorKind) X(getCursorSpelling) X(getCursorType) X(getCursorExtent) \
	X(getCursorLocation) X(getCursorReferenced) \
	X(isCursorDefinition) X(CXXMethod_isConst) X(getUnqualifiedType) X(getCursorSemanticParent) \
	X(getSpecializedCursorTemplate) X(getCursorResultType) X(getCursorUSR) \
	\
	X(getCanonicalCursor) X(hashCursor) X(equalCursors) \
	X(getNullCursor) X(Cursor_isNull) X(getTypedefDeclUnderlyingType) \
	X(getTypeSpelling) X(getCanonicalType) X(getPointeeType) X(getElementType) \
	X(getAddressSpace) X(getTypeDeclaration) X(isConstQualifiedType) \
	X(Type_getSizeOf) X(Type_getAlignOf) X(Cursor_getOffsetOfField) \
	X(getRangeStart) X(getRangeEnd) X(getExpansionLocation) X(getFileLocation) X(getEnumConstantDeclValue) X(getPresumedLocation) \
	X(getCursorBinaryOperatorKind) X(getCursorUnaryOperatorKind) \
	X(getLocationForOffset) X(getRange) \
	X(tokenize) X(disposeTokens) X(getTokenExtent) X(getTokenKind) \
	X(getFile) X(File_isEqual) X(getFileName) X(getIncludedFile) X(getFileContents) \
	X(isFileMultipleIncludeGuarded)

struct ClangApi {
#define HUSK_CLANG_POINTER(name) decltype(&clang_##name) name = nullptr;
	HUSK_CLANG_FUNCTIONS(HUSK_CLANG_POINTER)
#undef HUSK_CLANG_POINTER
};

/* Loads the library on first use. Prints an error and returns false on
   failure. */
bool load_clang();
const ClangApi& clang();

std::string to_string(CXString string);

/* A position in a source file. Code from a macro has the position where
   the macro is used. */
struct Position {
	CXFile file = nullptr;
	unsigned line = 0;
	unsigned column = 0;
	unsigned offset = 0;
};
Position position_of(CXSourceLocation location);

struct Token {
	std::string_view text;   /* refers to the file contents held by Clang */
	unsigned begin;
	unsigned end;
	CXTokenKind kind;
};

/* Consecutive tokens, owned by a Source. */
class TokenRange {
public:
	TokenRange(const Token* begin, const Token* end) : m_begin(begin), m_end(end) {}
	const Token* begin() const { return m_begin; }
	const Token* end() const { return m_end; }
	size_t size() const { return (size_t)(m_end - m_begin); }
	bool empty() const { return m_begin == m_end; }
	const Token& operator[](size_t i) const { return m_begin[i]; }
	const Token& back() const { return m_end[-1]; }

private:
	const Token* m_begin;
	const Token* m_end;
};

/* The files of a translation unit. Tokenises each file once. */
class Source {
public:
	/* prelude is the path of the file included ahead of the source. */
	Source(CXTranslationUnit unit, const std::string& prelude);

	CXTranslationUnit unit() const { return m_unit; }

	/* True for a declaration of the kernel source, false for one of
	   the prelude. */
	bool contains(CXCursor cursor) const;

	/* The tokens of a file between two offsets, without comments. */
	TokenRange tokens(CXFile file, unsigned begin, unsigned end);
	TokenRange tokens(CXFile file);

private:
	const std::vector<Token>& all(CXFile file);

	CXTranslationUnit m_unit;
	CXFile m_prelude;
	std::unordered_map<CXFile, std::vector<Token>> m_tokens;
};

/* Hashing for containers keyed by declaration. Use canonical cursors,
   so that every declaration of an entity is the same key. */
struct CursorHash {
	size_t operator()(CXCursor cursor) const { return clang().hashCursor(cursor); }
};
struct CursorEqual {
	bool operator()(CXCursor a, CXCursor b) const { return clang().equalCursors(a, b) != 0; }
};
typedef std::unordered_set<CXCursor, CursorHash, CursorEqual> CursorSet;

/* Calls visit(child) for each direct child. */
template<typename Visit>
void for_each_child(CXCursor cursor, Visit visit)
{
	clang().visitChildren(cursor, [](CXCursor child, CXCursor, CXClientData data) {
		(*(Visit*)data)(child);
		return CXChildVisit_Continue;
	}, &visit);
}

} } /* namespace husk::frontend */
