# Translates a source and compiles the result. Variables: TOOL, SOURCE,
# LANG, OUTPUT, and the lists TOOL_ARGS and COMPILE.
get_filename_component(name "${SOURCE}" NAME_WE)
get_filename_component(dir "${SOURCE}" DIRECTORY)
execute_process(
	COMMAND "${TOOL}" "${SOURCE}" -I "${dir}" ${TOOL_ARGS} --lang ${LANG} --program ${name} --text -o "${OUTPUT}"
	RESULT_VARIABLE result)
if(result)
	message(FATAL_ERROR "translation failed")
endif()
execute_process(COMMAND ${COMPILE} "${OUTPUT}" -o "${OUTPUT}.out" RESULT_VARIABLE result)
if(result)
	message(FATAL_ERROR "${LANG} refuses the translation")
endif()
