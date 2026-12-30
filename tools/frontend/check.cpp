#include "check.h"

#include <algorithm>
#include <map>
#include <vector>

namespace husk { namespace frontend {

bool is_work_item_query(std::string_view name)
{
	return name == "get_global_id" || name == "get_local_id" ||
	       name == "get_group_id" || name == "get_local_size";
}

bool is_address_space(std::string_view token)
{
	return token == "__global" || token == "__constant" ||
	       token == "__local" || token == "__private";
}

std::string annotation_of(CXCursor declaration)
{
	std::string out;
	for_each_child(declaration, [&](CXCursor child) {
		if (clang().getCursorKind(child) == CXCursor_AnnotateAttr)
			out = to_string(clang().getCursorSpelling(child));
	});
	return out;
}

bool is_swizzle(std::string_view name)
{
	return name == "xy" || name == "yz" || name == "xz" || name == "zw" ||
	       name == "xyz" || name == "yzw";
}

namespace {

bool is_function(CXCursorKind kind)
{
	return kind == CXCursor_FunctionDecl || kind == CXCursor_FunctionTemplate ||
	       kind == CXCursor_CXXMethod || kind == CXCursor_Constructor ||
	       kind == CXCursor_ConversionFunction;
}

bool is_entry(CXCursor function)
{
	return annotation_of(function).compare(0, 11, "husk.kernel") == 0;
}

/* Returns the declaration that identifies a function: the template for a
   specialisation, otherwise the first declaration. */
CXCursor representative(CXCursor function)
{
	const CXCursor pattern = clang().getSpecializedCursorTemplate(function);
	return clang().getCanonicalCursor(clang().Cursor_isNull(pattern) ? function : pattern);
}

/* Call graph of the source. */
class CallGraph {
public:
	struct Function {
		CXCursor definition = clang().getNullCursor();   /* null if not in the source */
		CursorSet calls;
	};
	std::unordered_map<CXCursor, Function, CursorHash, CursorEqual> functions;
	std::vector<CXCursor> defined;   /* keys of functions, in source order */

	void add_definition(CXCursor key, CXCursor definition)
	{
		Function& function = functions[key];
		if (clang().Cursor_isNull(function.definition))
			defined.push_back(key);
		function.definition = definition;
	}

	void add_call(CXCursor caller, CXCursor cursor)
	{
		const CXCursor callee = clang().getCursorReferenced(cursor);
		if (clang().Cursor_isNull(callee))
			return;
		functions[caller].calls.insert(representative(callee));
	}

	/* Returns true if a function can call itself, directly or
	   indirectly. */
	bool is_recursive(CXCursor self) const
	{
		CursorSet seen;
		std::vector<CXCursor> open = { self };
		while (!open.empty()) {
			const auto it = functions.find(open.back());
			open.pop_back();
			if (it == functions.end())
				continue;
			for (CXCursor callee : it->second.calls) {
				if (clang().equalCursors(callee, self))
					return true;
				if (seen.insert(callee).second)
					open.push_back(callee);
			}
		}
		return false;
	}
};

class Checker {
public:
	Source& source;
	Diagnostics& diagnostics;
	CallGraph graph;
	CXCursor parent = clang().getNullCursor();       /* parent of the current cursor */
	CXCursor function = clang().getNullCursor();     /* enclosing function */
	CXCursor function_key = clang().getNullCursor();
	std::map<std::string, std::string> signatures;   /* signature without address spaces -> full signature */

	Checker(Source& s, Diagnostics& d) : source(s), diagnostics(d) {}

	void fail(CXCursor cursor, const std::string& message)
	{
		diagnostics.error(cursor, message);
	}

	/* The source tokens of a cursor. Code from a macro maps to the place
	   where the macro is used. */
	TokenRange tokens(CXCursor cursor)
	{
		const CXSourceRange extent = clang().getCursorExtent(cursor);
		const Position begin = position_of(clang().getRangeStart(extent));
		const Position end = position_of(clang().getRangeEnd(extent));
		return source.tokens(begin.file, begin.offset, end.offset);
	}

	void walk(CXCursor scope);
};

/* ---- Rules ----

   Each rule checks one cursor and reports violations. */

/* (float3)(x, y, z) compiles in Metal and CUDA, but as a comma
   expression that sets every component to z. */
void check_vector_literal(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	if (kind != CXCursor_CompoundLiteralExpr)
		return;
	const CXType type = clang().getCursorType(cursor);
	const std::string name = to_string(clang().getTypeSpelling(type));
	const TokenRange tokens = checker.tokens(cursor);
	/* the float3(...) macro in builtins.h also expands to this form */
	if (clang().getCanonicalType(type).kind == CXType_ExtVector &&
	    !tokens.empty() && tokens[0].text != name)
		checker.fail(cursor, "vector literal (" + name + ")(...) is a comma "
			"expression in Metal and CUDA; write " + name + "(...)");
}

/* Clang parses __private at the start of a statement as an attribute of
   the statement, so the declaration does not include it. */
bool follows_private(Checker& checker, CXCursor declaration)
{
	const Position begin = position_of(
		clang().getRangeStart(clang().getCursorExtent(declaration)));
	const TokenRange before = checker.source.tokens(begin.file, 0, begin.offset);
	return !before.empty() && before.back().text == "__private";
}

/* Metal has no default address space, so kernels must state one. */
void check_address_space(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	CXType type;
	if (kind == CXCursor_VarDecl || kind == CXCursor_ParmDecl || kind == CXCursor_FieldDecl)
		type = clang().getCursorType(cursor);
	else if (kind == CXCursor_TypedefDecl || kind == CXCursor_TypeAliasDecl)
		type = clang().getTypedefDeclUnderlyingType(cursor);
	else if (is_function(kind) && kind != CXCursor_Constructor)
		type = clang().getCursorResultType(cursor);
	else
		return;

	int needed = 0;
	while (type.kind == CXType_Pointer || type.kind == CXType_LValueReference ||
	       type.kind == CXType_RValueReference) {
		needed++;
		type = clang().getPointeeType(type);
	}

	static const std::string_view SHORT[] = {
		"global", "constant", "local", "private", "kernel", "generic", "__generic" };
	const std::string name = to_string(clang().getCursorSpelling(cursor));
	int named = 0;
	const TokenRange tokens = checker.tokens(cursor);
	const bool written_out = is_function(kind) || name.empty() ||
		std::any_of(tokens.begin(), tokens.end(), [&](const Token& t) { return t.text == name; });
	if (!written_out)
		return;   /* declared by a macro; the target's compiler checks it */
	for (const Token& token : tokens) {
		/* stop at the initialiser, parameters or body */
		if (token.text == "=" || token.text == "{" || token.text == name ||
		    (is_function(kind) && token.text == "("))
			break;
		if (std::find(std::begin(SHORT), std::end(SHORT), token.text) != std::end(SHORT))
			return checker.fail(cursor, "'" + std::string(token.text) + "' is not supported" +
				(token.text.find("generic") == std::string::npos
					? "; write __" + std::string(token.text) : std::string()));
		named += is_address_space(token.text);
	}
	if (named < needed && !clang().Cursor_isNull(checker.function))
		named += follows_private(checker, cursor);
	if (named < needed)
		checker.fail(cursor, std::string(is_function(kind) ? "the result of '" : "'") + name +
			"' is a pointer or reference without an address space; add __global, "
			"__constant, __local or __private");
}

/* The address space of an expression, or of what it points to, before
   Clang's implicit conversions. */
AddressSpace space_of(CXCursor expression)
{
	const CXCursorKind kind = clang().getCursorKind(expression);
	if (kind == CXCursor_UnexposedExpr || kind == CXCursor_ParenExpr) {
		int children = 0;
		CXCursor inner = expression;
		for_each_child(expression, [&](CXCursor child) { children++; inner = child; });
		const CXTypeKind outer_kind =
			clang().getCanonicalType(clang().getCursorType(expression)).kind;
		const CXTypeKind inner_kind =
			clang().getCanonicalType(clang().getCursorType(inner)).kind;
		if (children == 1 && outer_kind == inner_kind)
			return space_of(inner);
	}
	const CXType type = clang().getCanonicalType(clang().getCursorType(expression));
	return (AddressSpace)clang().getAddressSpace(
		type.kind == CXType_Pointer ? clang().getPointeeType(type) : type);
}

bool is_elsewhere(AddressSpace space)
{
	return space == AddressSpace::GLOBAL || space == AddressSpace::LOCAL ||
	       space == AddressSpace::CONSTANT;
}

/* Clang treats __private as generic (builtins.h) and converts any
   pointer or reference to it. Metal has no such conversion, so the next
   two rules reject it. */
void fail_private(Checker& checker, CXCursor expression, const std::string& what)
{
	checker.fail(expression, what + " is __private; copy the value to a variable first");
}

bool is_generic(CXCursor expression)
{
	CXType type = clang().getCanonicalType(clang().getCursorType(expression));
	if (type.kind == CXType_Pointer)
		type = clang().getPointeeType(type);
	return clang().getAddressSpace(type) == (unsigned)AddressSpace::GENERIC;
}

/* Returns true for implicit copy operations, which have the same
   location as their struct. Every target can copy structs between
   address spaces. */
bool is_implicit(CXCursor function)
{
	const Position own = position_of(clang().getCursorLocation(function));
	const Position type = position_of(
		clang().getCursorLocation(clang().getCursorSemanticParent(function)));
	return own.file == type.file && own.offset == type.offset;
}

void check_private_argument(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	if (kind != CXCursor_CallExpr)
		return;
	CXCursor callee = clang().getCursorReferenced(cursor);
	const CXCursor pattern = clang().getSpecializedCursorTemplate(callee);
	if (!clang().Cursor_isNull(pattern))
		callee = pattern;
	if (clang().Cursor_isNull(callee) || !checker.source.contains(callee) ||
	    is_implicit(callee))
		return;

	std::vector<CXCursor> parameters, arguments;
	for_each_child(callee, [&](CXCursor child) {
		if (clang().getCursorKind(child) == CXCursor_ParmDecl)
			parameters.push_back(child);
	});
	for_each_child(cursor, [&](CXCursor child) { arguments.push_back(child); });
	/* for a member operator such as a + b, the first argument is the
	   object */
	if (clang().getCursorKind(callee) == CXCursor_CXXMethod && !arguments.empty() &&
	    is_generic(arguments[0]) && is_elsewhere(space_of(arguments[0])))
		fail_private(checker, arguments[0], "the object of a member function");
	if (arguments.size() < parameters.size())
		return;   /* the call uses default arguments */
	arguments.erase(arguments.begin(), arguments.end() - (long)parameters.size());

	for (size_t i = 0; i < parameters.size(); ++i) {
		const CXTypeKind type = clang().getCursorType(parameters[i]).kind;
		if ((type != CXType_Pointer && type != CXType_LValueReference) ||
		    !is_elsewhere(space_of(arguments[i])))
			continue;
		for (const Token& token : checker.tokens(parameters[i]))
			if (token.text == "__private")
				fail_private(checker, arguments[i], "parameter '" +
					to_string(clang().getCursorSpelling(parameters[i])) + "'");
	}
}

/* Applies the same rule outside calls: to initialisers, assignments,
   returned pointers and p->method(). */
void check_private_conversion(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	const CXCursorKind parent = clang().getCursorKind(checker.parent);
	if (kind != CXCursor_UnexposedExpr || parent == CXCursor_CallExpr ||
	    parent == CXCursor_UnexposedExpr || !is_generic(cursor) ||
	    !is_elsewhere(space_of(cursor)))
		return;
	fail_private(checker, cursor, parent == CXCursor_MemberRefExpr
		? "the object of a member function" : "the pointer or reference this converts to");
}

void check_double_literal(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	if (kind == CXCursor_FloatingLiteral &&
	    clang().getCursorType(cursor).kind == CXType_Double)
		checker.fail(cursor, "floating-point literal needs an f suffix; without it, some targets use double");
}

void check_lambda(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	if (kind == CXCursor_LambdaExpr)
		checker.fail(cursor, "lambdas are not supported; use a struct with operator()");
}

/* Work-item queries use the entry's parameters, so other functions
   cannot call them. */
void check_work_item_query(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	if (kind != CXCursor_CallExpr || is_entry(checker.function))
		return;
	const std::string name = to_string(clang().getCursorSpelling(cursor));
	if (is_work_item_query(name))
		checker.fail(cursor, name + "() can only be called in a kernel; pass the result as an argument");
}

void check_swizzle(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	const std::string field = to_string(clang().getCursorSpelling(cursor));
	if (kind == CXCursor_FieldDecl && is_swizzle(field))
		checker.fail(cursor, "field '" + field + "' has the same name as a swizzle");
	if (kind != CXCursor_UnexposedExpr)
		return;
	const TokenRange tokens = checker.tokens(cursor);
	if (tokens.size() < 3 || tokens.back().kind != CXToken_Identifier)
		return;
	const Token& access = tokens[tokens.size() - 2];
	if (access.text != "." && access.text != "->")
		return;
	/* an implicit conversion has the same tokens as its operand */
	bool of_vector = false;
	for_each_child(cursor, [&](CXCursor child) {
		const CXTypeKind type = clang().getCanonicalType(clang().getCursorType(child)).kind;
		of_vector = (type == CXType_ExtVector || type == CXType_Pointer) &&
			position_of(clang().getRangeEnd(clang().getCursorExtent(child))).offset <= access.begin;
	});
	const std::string name(tokens.back().text);
	const bool component = name == "x" || name == "y" || name == "z" || name == "w";
	if (of_vector && !component && !is_swizzle(name))
		checker.fail(cursor, "swizzle ." + name + " is not supported");
}

/* CUDA and native code have a single address space, so overloads that
   differ only in address space would be redefinitions. */
void check_overload(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	if (!is_function(kind))
		return;
	const std::string type =
		to_string(clang().getTypeSpelling(clang().getCanonicalType(clang().getCursorType(cursor))));
	std::string bare = type;
	for (const char* space : { "__global ", "__constant ", "__local ", "__private ", "__generic ",
	                           " __global", " __constant", " __local", " __private", " __generic" }) {
		const std::string text = space;
		for (size_t at; (at = bare.find(text)) != std::string::npos; )
			bare.erase(at, text.size());
	}
	const std::string scope =
		to_string(clang().getCursorUSR(clang().getCursorSemanticParent(cursor)));
	const std::string name = to_string(clang().getCursorSpelling(cursor));
	const auto known = checker.signatures.emplace(scope + "::" + name + " " + bare, type).first;
	if (known->second != type)
		checker.fail(cursor, "overloads of '" + name + "' differ only in address space, which "
			"CUDA and native code do not have; use a template for the pointer type");
}

/* ---- Loops ----

   A loop whose only exit depends on buffer contents may never end if
   the data is wrong, which can hang the GPU. A limited loop has an exit
   that compares a variable updated by the loop with a value that is not
   read from memory. */

std::vector<CXCursor> children_of(CXCursor cursor)
{
	std::vector<CXCursor> out;
	for_each_child(cursor, [&](CXCursor child) { out.push_back(child); });
	return out;
}

bool is_loop(CXCursorKind kind)
{
	return kind == CXCursor_ForStmt || kind == CXCursor_WhileStmt || kind == CXCursor_DoStmt;
}

/* Returns the variable or field that an expression refers to, ignoring
   conversions. Null for other expressions. */
CXCursor named_by(CXCursor expression)
{
	const CXCursorKind kind = clang().getCursorKind(expression);
	const std::vector<CXCursor> children = children_of(expression);
	if ((kind == CXCursor_UnexposedExpr || kind == CXCursor_ParenExpr ||
	     kind == CXCursor_UnaryOperator) && children.size() == 1)
		return named_by(children[0]);
	if (kind != CXCursor_DeclRefExpr && kind != CXCursor_MemberRefExpr)
		return clang().getNullCursor();
	return clang().getCanonicalCursor(clang().getCursorReferenced(expression));
}

/* Finds the variables that a loop increments, decrements or updates with
   a compound assignment. */
void find_steps(CXCursor cursor, CursorSet& steps)
{
	const CXCursorKind kind = clang().getCursorKind(cursor);
	const std::vector<CXCursor> children = children_of(cursor);
	if (kind == CXCursor_UnaryOperator && !children.empty()) {
		const CXUnaryOperatorKind op = clang().getCursorUnaryOperatorKind(cursor);
		if (op == CXUnaryOperator_PreInc || op == CXUnaryOperator_PreDec ||
		    op == CXUnaryOperator_PostInc || op == CXUnaryOperator_PostDec)
			steps.insert(named_by(children[0]));
	} else if (kind == CXCursor_CompoundAssignOperator && !children.empty()) {
		steps.insert(named_by(children[0]));
	}
	for (CXCursor child : children)
		find_steps(child, steps);
}

/* Returns true if an expression may read global, local or constant
   memory. Any call counts as a read. */
bool may_load(CXCursor cursor)
{
	const CXCursorKind kind = clang().getCursorKind(cursor);
	if (kind == CXCursor_CallExpr || is_elsewhere(space_of(cursor)))
		return true;
	for (CXCursor child : children_of(cursor))
		if (may_load(child))
			return true;
	return false;
}

/* Returns true if a condition limits the loop. junction is the operator
   for which one operand is enough: && in a loop condition, || in an exit
   condition. */
bool is_limit(CXCursor condition, CXBinaryOperatorKind junction,
              const CursorSet& steps)
{
	const CXCursorKind kind = clang().getCursorKind(condition);
	const std::vector<CXCursor> children = children_of(condition);
	if ((kind == CXCursor_UnexposedExpr || kind == CXCursor_ParenExpr) && children.size() == 1)
		return is_limit(children[0], junction, steps);
	if (kind != CXCursor_BinaryOperator || children.size() != 2)
		return false;
	const CXBinaryOperatorKind op = clang().getCursorBinaryOperatorKind(condition);
	if (op == junction)
		return is_limit(children[0], junction, steps) || is_limit(children[1], junction, steps);
	if (op < CXBinaryOperator_LT || op > CXBinaryOperator_NE)
		return false;
	const auto counts = [&](CXCursor side, CXCursor other) {
		return steps.count(named_by(side)) && !may_load(other);
	};
	return counts(children[0], children[1]) || counts(children[1], children[0]);
}

/* Returns true if a statement can exit the enclosing loop. Ignores
   nested loops. */
bool leaves(CXCursor statement)
{
	const CXCursorKind kind = clang().getCursorKind(statement);
	if (kind == CXCursor_BreakStmt || kind == CXCursor_ReturnStmt)
		return true;
	for (CXCursor child : children_of(statement))
		if (!is_loop(clang().getCursorKind(child)) && leaves(child))
			return true;
	return false;
}

/* Finds exits such as: if (++rounds == LIMIT) break; */
bool has_limited_exit(CXCursor body, const CursorSet& steps)
{
	const CXCursorKind kind = clang().getCursorKind(body);
	const std::vector<CXCursor> children = children_of(body);
	if (kind == CXCursor_IfStmt && children.size() >= 2 && leaves(children[1]) &&
	    is_limit(children[0], CXBinaryOperator_LOr, steps))
		return true;
	for (CXCursor child : children)
		if (!is_loop(clang().getCursorKind(child)) && has_limited_exit(child, steps))
			return true;
	return false;
}

void check_loop_limit(Checker& checker, CXCursor cursor, CXCursorKind kind)
{
	if (!is_loop(kind))
		return;
	CursorSet steps;
	find_steps(cursor, steps);
	steps.erase(clang().getNullCursor());
	/* the index of the condition depends on which parts are present, so
	   check every child */
	for (CXCursor child : children_of(cursor))
		if (is_limit(child, CXBinaryOperator_LAnd, steps))
			return;
	if (!has_limited_exit(cursor, steps))
		checker.diagnostics.warning(cursor, "this loop may never end if the data it reads is "
			"wrong; add an iteration limit");
}

typedef void (*Rule)(Checker&, CXCursor, CXCursorKind);

const Rule RULES[] = {
	check_vector_literal, check_address_space, check_private_argument,
	check_private_conversion, check_double_literal, check_lambda,
	check_work_item_query, check_swizzle, check_overload,
	check_loop_limit };

void Checker::walk(CXCursor scope)
{
	for_each_child(scope, [&](CXCursor cursor) {
		if (!source.contains(cursor))
			return;
		const CXCursorKind kind = clang().getCursorKind(cursor);
		parent = scope;
		for (Rule rule : RULES)
			rule(*this, cursor, kind);
		if (kind == CXCursor_CallExpr)
			graph.add_call(function_key, cursor);
		if (!is_function(kind))
			return walk(cursor);

		const CXCursor outer = function;
		const CXCursor outer_key = function_key;
		function = cursor;
		function_key = representative(cursor);
		if (clang().isCursorDefinition(cursor))
			graph.add_definition(function_key, cursor);
		walk(cursor);
		function = outer;
		function_key = outer_key;
	});
}

/* ---- Rules about the whole program ---- */

/* Metal does not support recursion. Templates that call themselves with
   other arguments are allowed because they are expanded at compile time. */
void check_recursion(Checker& checker)
{
	for (CXCursor self : checker.graph.defined)
		if (checker.graph.is_recursive(self))
			checker.fail(checker.graph.functions[self].definition, "'" +
				to_string(clang().getCursorSpelling(self)) + "' is recursive");
}

} /* anonymous namespace */

void check_rules(Source& source, Diagnostics& diagnostics)
{
	Checker checker(source, diagnostics);
	checker.walk(clang().getTranslationUnitCursor(source.unit()));
	check_recursion(checker);
}

} } /* namespace husk::frontend */
