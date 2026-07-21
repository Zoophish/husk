# Offline kernel compilers husk's packaging modes depend on.
#
#   husk_toolchain_clspv()
#       Provides clspv (OpenCL C -> Vulkan SPIR-V). Uses a clspv found
#       on PATH (or HUSK_CLSPV_EXECUTABLE) when available; otherwise
#       fetches a pinned revision and builds it as an external project.
#       Sets HUSK_CLSPV in the caller's scope to the executable path
#       and defines the husk_clspv target other targets can depend on.
#
# clspv has no binary distribution, so the fallback build compiles its
# pinned LLVM checkout — slow (tens of minutes) but one-off: it lands
# in HUSK_TOOLCHAIN_DIR, which defaults to a per-user cache so wiping a
# project build tree never repeats it.

set(HUSK_TOOLCHAIN_DIR "$ENV{HOME}/.cache/husk/toolchain" CACHE PATH
	"Directory where husk builds and caches offline kernel compilers")

# Pinned 2026-07-16; dependency commits come from clspv's own deps.json.
set(HUSK_CLSPV_GIT_TAG "8210f9dad6c20ab6bc1a9e91dd311246b192318b" CACHE STRING
	"clspv revision to fetch when building the toolchain")

function(husk_toolchain_clspv)
	if(HUSK_CLSPV)
		return()
	endif()

	find_program(HUSK_CLSPV_EXECUTABLE clspv)
	if(HUSK_CLSPV_EXECUTABLE)
		set(HUSK_CLSPV "${HUSK_CLSPV_EXECUTABLE}" PARENT_SCOPE)
		add_custom_target(husk_clspv)  # already satisfied
		message(STATUS "husk: using clspv at ${HUSK_CLSPV_EXECUTABLE}")
		return()
	endif()

	set(clspv_bin "${HUSK_TOOLCHAIN_DIR}/clspv-build/bin/clspv")
	if(EXISTS "${clspv_bin}")
		set(HUSK_CLSPV "${clspv_bin}" PARENT_SCOPE)
		add_custom_target(husk_clspv)
		message(STATUS "husk: using cached clspv at ${clspv_bin}")
		return()
	endif()

	find_package(Python3 COMPONENTS Interpreter REQUIRED)
	include(ExternalProject)
	message(STATUS "husk: clspv not found; it will be fetched and built "
		"into ${HUSK_TOOLCHAIN_DIR} (first build compiles LLVM — slow)")

	# Sources and build live in the toolchain cache, not the build tree.
	ExternalProject_Add(husk_clspv
		PREFIX            "${HUSK_TOOLCHAIN_DIR}/clspv-ep"
		# The build dir must sit outside SOURCE_DIR: the download step
		# re-clones into SOURCE_DIR, deleting anything nested there.
		SOURCE_DIR        "${HUSK_TOOLCHAIN_DIR}/clspv"
		BINARY_DIR        "${HUSK_TOOLCHAIN_DIR}/clspv-build"
		GIT_REPOSITORY    https://github.com/google/clspv.git
		GIT_TAG           ${HUSK_CLSPV_GIT_TAG}
		GIT_SHALLOW       FALSE  # pinned commit; shallow clones cannot fetch by sha
		UPDATE_DISCONNECTED TRUE
		PATCH_COMMAND     ${Python3_EXECUTABLE} utils/fetch_sources.py --shallow
		CMAKE_ARGS        -DCMAKE_BUILD_TYPE=Release
		BUILD_COMMAND     ${CMAKE_COMMAND} --build . --target clspv
		INSTALL_COMMAND   ""
		BUILD_BYPRODUCTS  "${clspv_bin}"
		USES_TERMINAL_BUILD TRUE)

	set(HUSK_CLSPV "${clspv_bin}" PARENT_SCOPE)
endfunction()
