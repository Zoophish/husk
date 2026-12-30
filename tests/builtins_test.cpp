/* Checks the compatibility headers against builtins.h.

   builtins_test names <tools dir> <CUDA declarations>
     Every target's headers define only names builtins.h declares,
     apart from their own __husk_ ones.

   builtins_test calls <tools dir> <output.husk>
     Writes a kernel that uses each built-in once per overload, to be
     translated and compiled for every target. */

#include "../tools/frontend/clang.h"
#include "../tools/frontend/emit.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace husk::frontend;

namespace {

struct Unit {
	CXIndex index = clang().createIndex(0, 0);
	CXTranslationUnit handle = nullptr;

	/* Parses the headers with an empty source. Errors are ignored,
	   because Clang cannot fully parse some target languages. */
	Unit(std::vector<std::string> args, const std::vector<std::string>& headers)
	{
		for (const std::string& header : headers)
			args.insert(args.end(), { "-include", header });
		std::vector<const char*> argv;
		for (const std::string& arg : args)
			argv.push_back(arg.c_str());
		CXUnsavedFile main = { "main.cpp", "", 0 };
		clang().parseTranslationUnit2(index, "main.cpp", argv.data(), (int)argv.size(), &main, 1,
			CXTranslationUnit_DetailedPreprocessingRecord | CXTranslationUnit_KeepGoing, &handle);
	}
	~Unit()
	{
		clang().disposeTranslationUnit(handle);
		clang().disposeIndex(index);
	}
};

const std::vector<std::string> KERNEL_ARGS = { "-target", "spir64", "-cl-no-stdinc",
	"-x", "clcpp", "-cl-std=clc++2021",
	"-Xclang", "-cl-ext=-all,+__opencl_c_generic_address_space", "-DHUSK_HAVE_SUB_GROUPS" };

/* Names that the files in dir declare or define, except undefined macros. */
std::set<std::string> names_in(const Unit& unit, const std::string& dir)
{
	std::set<std::string> names, removed;
	std::set<CXFile> files;
	for_each_child(clang().getTranslationUnitCursor(unit.handle), [&](CXCursor cursor) {
		const Position p = position_of(clang().getCursorLocation(cursor));
		if (!p.file || to_string(clang().getFileName(p.file)).compare(0, dir.size(), dir) != 0)
			return;
		files.insert(p.file);
		switch (clang().getCursorKind(cursor)) {
		case CXCursor_MacroDefinition:
		case CXCursor_FunctionDecl:
		case CXCursor_FunctionTemplate:
		case CXCursor_StructDecl:
		case CXCursor_ClassTemplate:
		case CXCursor_TypedefDecl:
		case CXCursor_VarDecl:
			names.insert(to_string(clang().getCursorSpelling(cursor)));
			break;
		default:
			break;
		}
	});
	Source source(unit.handle, "");
	for (CXFile file : files) {
		const TokenRange tokens = source.tokens(file);
		for (size_t i = 0; i + 2 < tokens.size(); ++i)
			if (tokens[i].text == "#" && tokens[i + 1].text == "undef")
				names.erase(std::string(tokens[i + 2].text));
	}
	return names;
}

int check_names(const std::string& tools, const std::string& cuda_declarations)
{
	std::set<std::string> declared =
		names_in(Unit(KERNEL_ARGS, { tools + "/frontend/builtins.h" }), tools);
	/* built into Clang */
	for (const char* word : { "__global", "__constant", "__local", "__private", "half" })
		declared.insert(word);

	int failures = 0;
	for (const char* name : { "opencl", "msl", "cuda", "native" }) {
		std::vector<std::string> headers;
		std::vector<std::string> args = { "-x", "c++", "-std=c++17", "-ferror-limit=0" };
		if (strcmp(name, "cuda") == 0)
			headers.push_back(cuda_declarations);
		if (strcmp(name, "msl") == 0)   /* stand-ins for Metal keywords */
			for (const char* define : { "device=", "constant=", "threadgroup=", "uint=unsigned",
			                            "half=short", "uint3=unsigned*" })
				args.push_back(std::string("-D") + define);
		const Target* target = find_target(name);
		for (const std::string& header : target->compat)
			headers.push_back(tools + "/" + header);
		const std::set<std::string> defined = names_in(Unit(args, headers), tools);
		if (defined.empty()) {
			fprintf(stderr, "FAIL: found nothing in the headers of %s\n", name);
			failures++;
		}
		for (const std::string& word : defined) {
			const bool internal = word.compare(0, 6, "__husk") == 0 || word.compare(0, 6, "__HUSK") == 0;
			/* the language has its own operators on vectors */
			const bool is_operator = word.compare(0, 8, "operator") == 0;
			if (internal || is_operator || declared.count(word))
				continue;
			fprintf(stderr, "FAIL: %s defines '%s', which builtins.h does not declare\n",
				name, word.c_str());
			failures++;
		}
	}
	return failures;
}

/* Returns an argument of the given type, using variables of the generated
   kernel. Empty if the type is not handled. */
std::string argument_for(CXType type)
{
	const CXType canonical = clang().getCanonicalType(type);
	switch (canonical.kind) {
	case CXType_Float:
		return "x";
	case CXType_Int:
		return "s[0]";
	case CXType_UInt:
		return "1u";
	case CXType_ULong:
		return "(size_t)0";
	case CXType_ExtVector: {
		std::string name = to_string(clang().getTypeSpelling(type));
		if (name.compare(0, 6, "const ") == 0)
			name.erase(0, 6);
		if (name.compare(0, 10, "__private ") == 0)
			name.erase(0, 10);
		return name + "(" + argument_for(clang().getElementType(canonical)) + ")";
	}
	case CXType_Pointer: {
		const CXType pointee = clang().getCanonicalType(clang().getPointeeType(canonical));
		const AddressSpace space = (AddressSpace)clang().getAddressSpace(pointee);
		if (pointee.kind == CXType_Half)
			return space == AddressSpace::CONSTANT ? "tiny" : "halves";
		const bool is_signed = pointee.kind == CXType_Int;
		if (space == AddressSpace::LOCAL)
			return is_signed ? "&ls" : "&lu";
		return is_signed ? "s" : "u";
	}
	default:
		return "";
	}
}

int write_calls(const std::string& tools, const std::string& path)
{
	const Unit unit(KERNEL_ARGS, { tools + "/frontend/builtins.h" });
	std::string body;
	int failures = 0;
	for_each_child(clang().getTranslationUnitCursor(unit.handle), [&](CXCursor cursor) {
		const Position p = position_of(clang().getCursorLocation(cursor));
		if (!p.file || to_string(clang().getFileName(p.file)).compare(0, tools.size(), tools) != 0)
			return;
		const std::string name = to_string(clang().getCursorSpelling(cursor));
		const CXCursorKind kind = clang().getCursorKind(cursor);
		if (kind == CXCursor_TypedefDecl)
			body += "\tsum += (float)sizeof(" + name + ");\n";
		if (kind != CXCursor_FunctionDecl)
			return;

		std::string call = name + "(";
		int count = 0;
		for_each_child(cursor, [&](CXCursor child) {
			if (clang().getCursorKind(child) != CXCursor_ParmDecl)
				return;
			const std::string argument = argument_for(clang().getCursorType(child));
			if (argument.empty()) {
				fprintf(stderr, "FAIL: no argument for %s\n", name.c_str());
				failures++;
			}
			call += (count++ ? ", " : "") + (name == "barrier" ? "CLK_LOCAL_MEM_FENCE" : argument);
		});
		call += ")";
		const CXTypeKind result =
			clang().getCanonicalType(clang().getCursorResultType(cursor)).kind;
		std::string line = result == CXType_Void ? "\t" + call + ";\n"
			: "\tsum += (float)" + call + (result == CXType_ExtVector ? ".x" : "") + ";\n";
		if (name.compare(0, 9, "sub_group") == 0)
			line = "#ifdef HUSK_HAVE_SUB_GROUPS\n" + line + "#endif\n";
		body += line;
	});
	for (const char* constant : { "M_PI_F", "M_1_PI_F", "INT_MAX", "UINT_MAX", "FLT_MAX",
	                              "FLT_EPSILON", "INFINITY", "CLK_GLOBAL_MEM_FENCE" })
		body += strcmp(constant, "CLK_GLOBAL_MEM_FENCE") == 0
			? "\tbarrier(CLK_GLOBAL_MEM_FENCE);\n"
			: std::string("\tsum += (float)") + constant + ";\n";

	std::ofstream(path) <<
		"/* Generated by builtins_test. */\n"
		"__kernel void builtins(__global uint* u, __global int* s, __global half* halves,\n"
		"                       __constant half* tiny, __global float* out, const float x)\n"
		"{\n\t__local uint lu;\n\t__local int ls;\n\tfloat sum = 0.0f;\n" << body <<
		"\tHUSK_PROF_ADD(0, 1);\n\tout[get_global_id(0)] = sum;\n}\n";
	return failures;
}

} /* anonymous namespace */

int main(int argc, char** argv)
{
	if (argc != 4 || !load_clang())
		return 2;
	const int failures = strcmp(argv[1], "names") == 0
		? check_names(argv[2], argv[3]) : write_calls(argv[2], argv[3]);
	if (failures)
		return 1;
	printf("ok\n");
	return 0;
}
