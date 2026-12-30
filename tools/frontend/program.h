#pragma once
/* The parsed form of a kernel program, produced by parse() and used by
   the emitters. Positions are byte offsets in the source files. */

#include <cstddef>
#include <string>
#include <vector>

namespace husk { namespace frontend {

/* Values match Clang's. */
enum class AddressSpace { NONE = 0, GLOBAL = 1, LOCAL = 2, CONSTANT = 3, PRIVATE = 4, GENERIC = 5 };

struct Span {
	int file = -1;        /* index into Program::files */
	unsigned begin = 0;
	unsigned end = 0;
};

struct Include {
	unsigned begin = 0;   /* from '#' to the closing quote */
	unsigned end = 0;
	int file = -1;        /* -1 for #pragma once, which is removed */
	std::string name;     /* as written */
};

struct File {
	std::string path;     /* path used in diagnostics */
	std::string text;
	bool guarded = false; /* included at most once */
	bool native = false;  /* true for a native replacement */
	std::vector<Include> includes;   /* sorted by position */
};

struct Parameter {
	std::string name;
	std::string type;         /* source text without const; the element type of a buffer */
	std::string declaration;  /* source text on one line */
	bool is_buffer = false;
	bool is_const = false;    /* constness of the value or pointee */
	AddressSpace space = AddressSpace::NONE;   /* for buffers */
	size_t size = 0;          /* in bytes; one element of a buffer */
	size_t align = 0;
};

struct Entry {
	std::string name;
	bool traces_rays = false;   /* __kernel_rt */
	bool defined = false;       /* false for a prototype */
	unsigned line = 0;
	bool has_barriers = false;
	Span whole;
	Span keyword;               /* __kernel or __kernel_rt */
	Span parameter_list;        /* between the parentheses */
	unsigned body = 0;          /* offset after the opening brace */
	std::vector<Parameter> parameters;
};

struct Field {
	std::string name;
	std::string type;
	size_t offset = 0;
	size_t size = 0;
};

/* A struct used by a kernel parameter, shared with the host. */
struct Record {
	std::string name;
	Span at;
	size_t size = 0;
	size_t align = 0;
	std::vector<Field> fields;
};

/* A member function. Targets without them turn it into a function that
   takes the object as its first argument. */
struct Method {
	std::string name;
	std::string owner;          /* the struct */
	Span whole;                 /* the definition */
	unsigned parameters = 0;    /* offset after the opening parenthesis */
	unsigned parameters_end = 0;
	unsigned body = 0;          /* offset of the opening brace */
	bool is_const = false;
	bool takes_parameters = false;
	unsigned after_struct = 0;  /* offset after the declaration of the struct */
	std::vector<unsigned> own_members;   /* offsets of fields and calls with an implicit this */
};

/* An enumerator with an initialiser. */
struct Enumerator {
	Span name;
	long long value = 0;
};

/* A variable declared auto, with its deduced type. */
struct AutoType {
	Span word;
	std::string type;
};

/* A vector swizzle such as .xyz. Some targets rewrite it as a call. */
struct Swizzle {
	Span name;
	bool assigned = false;      /* true if the swizzle is assigned to */
};

struct Program {
	std::vector<File> files;            /* the source file is first */
	std::vector<Entry> entries;
	std::vector<Record> records;
	std::vector<Span> local_variables;  /* __local declarations in entries */
	std::vector<Swizzle> swizzles;
	std::vector<Method> methods;
	std::vector<AutoType> autos;
	std::vector<Enumerator> enumerators;
	std::vector<Span> functions;        /* definitions at file scope, except kernels */
	std::vector<Span> work_item_queries;  /* positions of the function names */
};

} } /* namespace husk::frontend */
