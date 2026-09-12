# Kernel program embedding: declare languages and programs, then
# embed or stage them.

# Program source directory applied by load_programs(table): relative
# paths resolve against the module's directory at runtime. Configure it
# for development builds so installed kernel sources are compiled
# directly (and recompiled when they change); leave empty for builds
# that use only the embedded programs.
set(HUSK_PROGRAM_DIRECTORY "" CACHE STRING
	"Program source directory for load_programs (empty: embedded only)")

# enable embedded sources
option(HUSK_EMBED_PROGRAMS "Embed declared kernel programs in the target" ON)

# The generation functions run from the consumer's scope (husk is
# usually an add_subdirectory), so their state lives in global properties.
set_property(GLOBAL PROPERTY HUSK_TOOLS_DIR "${CMAKE_CURRENT_LIST_DIR}/../tools")

# ProgramDesc (husk.hpp) carries one source field per language, in this
# order; a language must have a field before it can be declared.
set_property(GLOBAL PROPERTY HUSK_PROGRAM_DESC_LANGUAGES opencl msl cuda)

# husk_add_language(<name> EXT <ext> [COMPILE <command>... BINARY_EXT <ext>])
# Declares a target language of the kernel tool: <name> is its
# --lang value, its compat header stem (tools/<name>_compat.h) and
# the ProgramDesc field it fills; EXT is the extension of staged
# translations. COMPILE runs an offline compiler over each staged
# translation, <SOURCE> and <OUTPUT> standing for the paths, and
# BINARY_EXT names what it produces. Each backend declares its
# language beside its sources.
function(husk_add_language name)
	cmake_parse_arguments(ARG "" "EXT;BINARY_EXT" "COMPILE" ${ARGN})
	get_property(desc_languages GLOBAL PROPERTY HUSK_PROGRAM_DESC_LANGUAGES)
	if(NOT name IN_LIST desc_languages)
		message(FATAL_ERROR "husk_add_language(${name}): ProgramDesc has no field for it")
	endif()
	if(NOT ARG_EXT)
		message(FATAL_ERROR "husk_add_language(${name}): EXT is required")
	endif()
	if(ARG_COMPILE AND NOT ARG_BINARY_EXT)
		message(FATAL_ERROR "husk_add_language(${name}): COMPILE needs BINARY_EXT")
	endif()
	set_property(GLOBAL APPEND PROPERTY HUSK_LANGUAGES "${name}")
	set_property(GLOBAL PROPERTY HUSK_LANGUAGE_${name}_EXT "${ARG_EXT}")
	set_property(GLOBAL PROPERTY HUSK_LANGUAGE_${name}_COMPILE "${ARG_COMPILE}")
	set_property(GLOBAL PROPERTY HUSK_LANGUAGE_${name}_BINARY_EXT "${ARG_BINARY_EXT}")
endfunction()

# husk_native_includes(<lang> <dir>...)
# Roots of a language's native replacements for portable
# includes. Each mirrors the include tree: translating for <lang>
# resolves "rt/query.cl" to <dir>/rt/query.cl when that exists,
# ahead of every other search path. A replacement stands in for
# the portable file entirely.
function(husk_native_includes lang)
	get_property(languages GLOBAL PROPERTY HUSK_LANGUAGES)
	if(NOT lang IN_LIST languages)
		message(FATAL_ERROR "husk_native_includes(${lang}): no such language declared")
	endif()
	foreach(dir ${ARGN})
		get_filename_component(dir "${dir}" ABSOLUTE)
		set_property(GLOBAL APPEND PROPERTY HUSK_LANGUAGE_${lang}_NATIVE_DIRS "${dir}")
	endforeach()
endfunction()

# husk_language_compat(<lang> <file>...)
# Extra compatibility headers for <lang>, placed ahead of its own
# in every translation; an extension's additions to the dialect.
function(husk_language_compat lang)
	get_property(languages GLOBAL PROPERTY HUSK_LANGUAGES)
	if(NOT lang IN_LIST languages)
		message(FATAL_ERROR "husk_language_compat(${lang}): no such language declared")
	endif()
	foreach(file ${ARGN})
		get_filename_component(file "${file}" ABSOLUTE)
		set_property(GLOBAL APPEND PROPERTY HUSK_LANGUAGE_${lang}_COMPAT_FILES "${file}")
	endforeach()
endfunction()

# husk_add_program(<name> SOURCE <file.cl> [INCLUDE_DIRS <dir>...])
# Declares a kernel program. The source is preprocessed at build
# time (quoted includes resolved against INCLUDE_DIRS and the
# source's own directory) and embedded as a byte array.
function(husk_add_program name)
	cmake_parse_arguments(ARG "" "SOURCE" "INCLUDE_DIRS" ${ARGN})
	if(NOT ARG_SOURCE)
		message(FATAL_ERROR "husk_add_program(${name}): SOURCE is required")
	endif()
	if(NOT name MATCHES "^[a-zA-Z_][a-zA-Z0-9_]*$")
		message(FATAL_ERROR "husk_add_program(${name}): name must be a valid C identifier")
	endif()

	get_filename_component(source "${ARG_SOURCE}" ABSOLUTE)
	set(include_dirs "")
	foreach(dir ${ARG_INCLUDE_DIRS})
		get_filename_component(dir "${dir}" ABSOLUTE)
		list(APPEND include_dirs "${dir}")
	endforeach()

	set_property(GLOBAL APPEND PROPERTY HUSK_PROGRAMS "${name}")
	set_property(GLOBAL PROPERTY HUSK_PROGRAM_${name}_SOURCE "${source}")
	set_property(GLOBAL PROPERTY HUSK_PROGRAM_${name}_INCLUDE_DIRS "${include_dirs}")
endfunction()

# husk_add_programs(SOURCES <file.cl>... [INCLUDE_DIRS <dir>...])
# Declares every listed .cl that defines a __kernel entry point
# as a program named by its file stem; include-only .cl libraries
# are skipped. Pair with a caller-side file(GLOB ...
# CONFIGURE_DEPENDS) to declare a whole directory.
function(husk_add_programs)
	cmake_parse_arguments(ARG "" "" "SOURCES;INCLUDE_DIRS" ${ARGN})
	set(declared 0)
	foreach(source ${ARG_SOURCES})
		file(READ "${source}" content)
		string(FIND "${content}" "__kernel" has_kernel)
		if(has_kernel EQUAL -1)
			continue()
		endif()
		get_filename_component(name "${source}" NAME_WE)
		husk_add_program(${name} SOURCE "${source}" INCLUDE_DIRS ${ARG_INCLUDE_DIRS})
		math(EXPR declared "${declared} + 1")
	endforeach()
	if(declared EQUAL 0)
		message(FATAL_ERROR "husk_add_programs: no listed source defines a __kernel entry point")
	endif()
endfunction()

# One run of the kernel tool: <program> translated for <lang> into
# <out>, as a byte array named NAME or as plain text without it.
function(_husk_translate program lang out)
	cmake_parse_arguments(ARG "" "NAME" "" ${ARGN})
	get_property(source GLOBAL PROPERTY HUSK_PROGRAM_${program}_SOURCE)
	get_property(include_dirs GLOBAL PROPERTY HUSK_PROGRAM_${program}_INCLUDE_DIRS)
	get_property(native_dirs GLOBAL PROPERTY HUSK_LANGUAGE_${lang}_NATIVE_DIRS)
	get_property(compat_files GLOBAL PROPERTY HUSK_LANGUAGE_${lang}_COMPAT_FILES)
	get_property(tools_dir GLOBAL PROPERTY HUSK_TOOLS_DIR)

	set(include_args "")
	set(deps "${source}")
	foreach(file ${compat_files})
		list(APPEND include_args --compat "${file}")
		list(APPEND deps "${file}")
	endforeach()
	foreach(dir ${native_dirs})
		list(APPEND include_args --native "${dir}")
		file(GLOB_RECURSE dir_files CONFIGURE_DEPENDS "${dir}/*.h" "${dir}/*.cl")
		list(APPEND deps ${dir_files})
	endforeach()
	foreach(dir ${include_dirs})
		list(APPEND include_args -I "${dir}")
		file(GLOB_RECURSE dir_files CONFIGURE_DEPENDS "${dir}/*.h" "${dir}/*.cl")
		list(APPEND deps ${dir_files})
	endforeach()

	set(profile_arg "")
	if(HUSK_PROFILE)
		set(profile_arg --profile)
	endif()
	if(ARG_NAME)
		set(emit --name ${ARG_NAME})
		set(comment "Embedding kernel program ${program} (${lang})")
	else()
		set(emit --text)
		set(comment "Translating ${program} (${lang})")
	endif()

	get_filename_component(out_dir "${out}" DIRECTORY)
	add_custom_command(
		OUTPUT "${out}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${out_dir}"
		COMMAND husk_kernel_tool "${source}" ${include_args}
			--lang ${lang} ${emit} ${profile_arg} -o "${out}"
		DEPENDS ${deps} "${tools_dir}/${lang}_compat.h" husk_kernel_tool
		COMMENT "${comment}"
		VERBATIM)
endfunction()

# husk_stage_programs(<dir> TARGET <name> [OUTPUTS <var>])
# Translates every declared program for each declared language
# into <dir> for directory loading, running the language's
# offline compiler where it has one. Building <name> refreshes
# anything edited; OUTPUTS receives the paths.
function(husk_stage_programs dir)
	cmake_parse_arguments(ARG "" "TARGET;OUTPUTS" "" ${ARGN})
	if(NOT ARG_TARGET)
		message(FATAL_ERROR "husk_stage_programs: TARGET is required")
	endif()
	get_property(programs GLOBAL PROPERTY HUSK_PROGRAMS)
	if(NOT programs)
		message(FATAL_ERROR "husk_stage_programs: no programs declared")
	endif()
	list(REMOVE_DUPLICATES programs)
	get_property(languages GLOBAL PROPERTY HUSK_LANGUAGES)

	set(outputs "")
	foreach(name ${programs})
		foreach(lang ${languages})
			get_property(ext GLOBAL PROPERTY HUSK_LANGUAGE_${lang}_EXT)
			set(out "${dir}/${name}.${ext}")
			_husk_translate(${name} ${lang} "${out}")
			list(APPEND outputs "${out}")

			get_property(compile GLOBAL PROPERTY HUSK_LANGUAGE_${lang}_COMPILE)
			if(compile)
				get_property(binary_ext GLOBAL PROPERTY HUSK_LANGUAGE_${lang}_BINARY_EXT)
				set(binary "${dir}/${name}.${binary_ext}")
				string(REPLACE "<SOURCE>" "${out}" compile "${compile}")
				string(REPLACE "<OUTPUT>" "${binary}" compile "${compile}")
				add_custom_command(
					OUTPUT "${binary}"
					COMMAND ${compile}
					DEPENDS "${out}"
					COMMENT "Compiling ${name}.${binary_ext}"
					VERBATIM)
				list(APPEND outputs "${binary}")
			endif()
		endforeach()
	endforeach()
	add_custom_target(${ARG_TARGET} ALL DEPENDS ${outputs})
	if(ARG_OUTPUTS)
		set(${ARG_OUTPUTS} ${outputs} PARENT_SCOPE)
	endif()
endfunction()

# husk_embed_programs(<target>)
# Generates husk_programs.h/.cpp covering every declared program
# and adds them to <target>. Code fetches kernels through the
# generated descriptors:
#
#     #include "husk_programs.h"
#     device->get_kernel(husk_programs::<name>, "<kernel>");
function(husk_embed_programs target)
	get_property(programs GLOBAL PROPERTY HUSK_PROGRAMS)
	if(NOT programs)
		message(FATAL_ERROR "husk_embed_programs(${target}): no programs declared")
	endif()
	if(NOT HUSK_EMBED_PROGRAMS AND HUSK_PROGRAM_DIRECTORY STREQUAL "")
		message(WARNING "husk_embed_programs(${target}): HUSK_EMBED_PROGRAMS is OFF "
			"and HUSK_PROGRAM_DIRECTORY is empty; programs will only load from a "
			"directory set at runtime")
	endif()
	list(REMOVE_DUPLICATES programs)
	get_property(languages GLOBAL PROPERTY HUSK_LANGUAGES)
	get_property(desc_languages GLOBAL PROPERTY HUSK_PROGRAM_DESC_LANGUAGES)

	set(gen_dir "${CMAKE_CURRENT_BINARY_DIR}/husk_generated")
	file(MAKE_DIRECTORY "${gen_dir}")

	set(inl_files "")
	set(header_decls "")
	set(source_defs "")
	set(table_entries "")
	foreach(name ${programs})
		# one initialiser per ProgramDesc source field, in struct order
		set(fields "")
		foreach(lang ${desc_languages})
			set(field "nullptr")
			if(HUSK_EMBED_PROGRAMS AND lang IN_LIST languages)
				set(inl "${gen_dir}/${name}_${lang}.inl")
				_husk_translate(${name} ${lang} "${inl}" NAME ${name}_${lang})
				list(APPEND inl_files "${inl}")
				string(APPEND source_defs "#include \"${name}_${lang}.inl\"\n")
				set(field "(const char*)${name}_${lang}")
			endif()
			string(APPEND fields "${field}, ")
		endforeach()

		string(APPEND header_decls "extern const husk::ProgramDesc ${name};\n")
		string(APPEND source_defs
			"const husk::ProgramDesc ${name} = { \"${name}\", ${fields}nullptr, 0 };\n\n")
		string(APPEND table_entries "\t&${name},\n")
	endforeach()

	list(LENGTH programs program_count)
	if(HUSK_PROGRAM_DIRECTORY STREQUAL "")
		set(table_directory "nullptr")
	else()
		set(table_directory "\"${HUSK_PROGRAM_DIRECTORY}\"")
	endif()
	string(APPEND header_decls
		"\nextern const husk::ProgramDesc* const all[${program_count}];\n"
		"constexpr int all_count = ${program_count};\n"
		"extern const husk::ProgramTable table;\n")
	string(APPEND source_defs
		"const husk::ProgramDesc* const all[${program_count}] = {\n${table_entries}};\n\n"
		"const husk::ProgramTable table = { all, ${program_count}, ${table_directory} };\n")

	# configure_file leaves the outputs untouched when content is unchanged
	file(WRITE "${gen_dir}/husk_programs.h.in"
		"/* Generated by husk. Do not edit. */\n"
		"#pragma once\n"
		"#include \"husk/husk.hpp\"\n\n"
		"namespace husk_programs {\n\n${header_decls}\n}\n")
	configure_file("${gen_dir}/husk_programs.h.in" "${gen_dir}/husk_programs.h" COPYONLY)

	file(WRITE "${gen_dir}/husk_programs.cpp.in"
		"/* Generated by husk. Do not edit. */\n"
		"#include \"husk_programs.h\"\n\n"
		"namespace husk_programs {\n\n${source_defs}}\n")
	configure_file("${gen_dir}/husk_programs.cpp.in" "${gen_dir}/husk_programs.cpp" COPYONLY)

	target_sources(${target} PRIVATE "${gen_dir}/husk_programs.cpp" ${inl_files})
	if(inl_files)
		set_source_files_properties("${gen_dir}/husk_programs.cpp"
			PROPERTIES OBJECT_DEPENDS "${inl_files}")
		set_source_files_properties(${inl_files} PROPERTIES HEADER_FILE_ONLY ON)
	endif()
	target_include_directories(${target} PRIVATE "${gen_dir}")
endfunction()
