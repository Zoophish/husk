# Kernel program embedding.
#
#   husk_add_program(<name> SOURCE <file.cl> [INCLUDE_DIRS <dir>...])
#       Declares a kernel program. The source is preprocessed at build
#       time (quoted includes resolved against INCLUDE_DIRS and the
#       source's own directory) and embedded as a byte array.
#
#   husk_add_programs(SOURCES <file.cl>... [INCLUDE_DIRS <dir>...])
#       Declares every listed .cl that defines a __kernel entry point
#       as a program named by its file stem; include-only .cl libraries
#       are skipped. Pair with a caller-side file(GLOB ...
#       CONFIGURE_DEPENDS) to declare a whole directory.
#
#   husk_embed_programs(<target>)
#       Generates husk_programs.h/.cpp covering every declared program
#       and adds them to <target>. Code fetches kernels through the
#       generated descriptors:
#
#           #include "husk_programs.h"
#           device->get_kernel(husk_programs::<name>, "<kernel>");

# Program source directory applied by load_programs(table): relative
# paths resolve against the module's directory at runtime. Configure it
# for development builds so installed kernel sources are compiled
# directly (and recompiled when they change); leave empty for builds
# that use only the embedded programs.
set(HUSK_PROGRAM_DIRECTORY "" CACHE STRING
	"Program source directory for load_programs (empty: embedded only)")

# enable embedded sources
option(HUSK_EMBED_PROGRAMS "Embed declared kernel programs in the target" ON)

set(HUSK_KERNEL_TOOL_PROFILE_ARG "")
if(HUSK_PROFILE)
	set(HUSK_KERNEL_TOOL_PROFILE_ARG --profile)
endif()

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

# husk_stage_programs(<dir> TARGET <name> [HEADERS <file>...]
#                     [OUTPUTS <var>])
#     Copies every .cl of the declared programs' include directories,
#     plus the listed headers, into <dir> for directory loading.
#     Building <name> refreshes the copies of anything edited;
#     OUTPUTS receives the staged paths.
function(husk_stage_programs dir)
	cmake_parse_arguments(ARG "" "TARGET;OUTPUTS" "HEADERS" ${ARGN})
	if(NOT ARG_TARGET)
		message(FATAL_ERROR "husk_stage_programs: TARGET is required")
	endif()
	get_property(programs GLOBAL PROPERTY HUSK_PROGRAMS)
	if(NOT programs)
		message(FATAL_ERROR "husk_stage_programs: no programs declared")
	endif()
	list(REMOVE_DUPLICATES programs)

	set(files "")
	foreach(name ${programs})
		get_property(source GLOBAL PROPERTY HUSK_PROGRAM_${name}_SOURCE)
		get_property(include_dirs GLOBAL PROPERTY HUSK_PROGRAM_${name}_INCLUDE_DIRS)
		list(APPEND files "${source}")
		foreach(inc ${include_dirs})
			file(GLOB inc_sources CONFIGURE_DEPENDS "${inc}/*.cl")
			list(APPEND files ${inc_sources})
		endforeach()
	endforeach()
	foreach(header ${ARG_HEADERS})
		get_filename_component(header "${header}" ABSOLUTE)
		list(APPEND files "${header}")
	endforeach()
	list(REMOVE_DUPLICATES files)

	set(outputs "")
	set(basenames "")
	foreach(file ${files})
		get_filename_component(fname "${file}" NAME)
		if(fname IN_LIST basenames)
			message(FATAL_ERROR
				"husk_stage_programs: duplicate staged name '${fname}'")
		endif()
		list(APPEND basenames "${fname}")
		set(out "${dir}/${fname}")
		add_custom_command(
			OUTPUT "${out}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${dir}"
			COMMAND ${CMAKE_COMMAND} -E copy "${file}" "${out}"
			DEPENDS "${file}"
			COMMENT "Staging ${fname}"
			VERBATIM)
		list(APPEND outputs "${out}")
	endforeach()
	add_custom_target(${ARG_TARGET} ALL DEPENDS ${outputs})
	if(ARG_OUTPUTS)
		set(${ARG_OUTPUTS} ${outputs} PARENT_SCOPE)
	endif()
endfunction()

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

	set(gen_dir "${CMAKE_CURRENT_BINARY_DIR}/husk_generated")
	file(MAKE_DIRECTORY "${gen_dir}")

	set(inl_files "")
	set(header_decls "")
	set(source_defs "")
	set(table_entries "")
	foreach(name ${programs})
		get_property(source GLOBAL PROPERTY HUSK_PROGRAM_${name}_SOURCE)
		get_property(include_dirs GLOBAL PROPERTY HUSK_PROGRAM_${name}_INCLUDE_DIRS)

		set(include_args "")
		set(deps "${source}")
		foreach(dir ${include_dirs})
			list(APPEND include_args -I "${dir}")
			file(GLOB_RECURSE dir_files CONFIGURE_DEPENDS "${dir}/*.h" "${dir}/*.cl")
			list(APPEND deps ${dir_files})
		endforeach()

		set(opencl_field "nullptr")
		set(msl_field "nullptr")
		if(HUSK_EMBED_PROGRAMS AND HUSK_BACKEND_OPENCL)
			set(inl "${gen_dir}/${name}_opencl.inl")
			add_custom_command(
				OUTPUT "${inl}"
				COMMAND husk_kernel_tool "${source}" ${include_args}
					--lang opencl --name ${name}_opencl -o "${inl}"
				DEPENDS ${deps} husk_kernel_tool
				COMMENT "Embedding kernel program ${name} (opencl)"
				VERBATIM)
			list(APPEND inl_files "${inl}")
			string(APPEND source_defs "#include \"${name}_opencl.inl\"\n")
			set(opencl_field "(const char*)${name}_opencl")
		endif()
		if(HUSK_EMBED_PROGRAMS AND HUSK_BACKEND_METAL)
			set(inl "${gen_dir}/${name}_msl.inl")
			add_custom_command(
				OUTPUT "${inl}"
				COMMAND husk_kernel_tool "${source}" ${include_args}
					--lang msl --name ${name}_msl ${HUSK_KERNEL_TOOL_PROFILE_ARG} -o "${inl}"
				DEPENDS ${deps} husk_kernel_tool
				COMMENT "Embedding kernel program ${name} (msl)"
				VERBATIM)
			list(APPEND inl_files "${inl}")
			string(APPEND source_defs "#include \"${name}_msl.inl\"\n")
			set(msl_field "(const char*)${name}_msl")
		endif()

		string(APPEND header_decls "extern const husk::ProgramDesc ${name};\n")
		string(APPEND source_defs
			"const husk::ProgramDesc ${name} = { \"${name}\", ${opencl_field}, ${msl_field}, nullptr, 0 };\n\n")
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
