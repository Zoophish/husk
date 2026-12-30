# Offline kernel compilers husk's packaging modes depend on.

set(HUSK_TOOLCHAIN_DIR "$ENV{HOME}/.cache/husk/toolchain" CACHE PATH
	"Directory where husk builds and caches offline kernel compilers")

# Pinned prebuilt libclang: the archives the libclang Python package
# publishes for each platform, used as plain archives. The C interface
# headers come from the same LLVM release.
set(HUSK_LIBCLANG_VERSION "18.1.1")
set(HUSK_LIBCLANG "" CACHE FILEPATH
	"libclang library for the kernel tool, LLVM 17 or newer (empty: fetch ${HUSK_LIBCLANG_VERSION})")

# Pinned 2026-07-16; dependency commits come from clspv's own deps.json.
set(HUSK_CLSPV_GIT_TAG "8210f9dad6c20ab6bc1a9e91dd311246b192318b" CACHE STRING
	"clspv revision to fetch when building the toolchain")

# Provides clspv (OpenCL C -> Vulkan SPIR-V): one found on PATH or at
# HUSK_CLSPV_EXECUTABLE, else a pinned revision fetched and built as an
# external project. Sets HUSK_CLSPV in the caller's scope to the
# executable and defines the husk_clspv target to depend on.
#
# clspv has no binary distribution, so the fallback build compiles its
# pinned LLVM checkout: slow (tens of minutes) but one-off, landing in
# HUSK_TOOLCHAIN_DIR, a per-user cache that outlives project build trees.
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


# Downloads <url> to <file> unless the file exists with the same hash.
function(_husk_fetch url hash file)
	if(EXISTS "${file}")
		file(SHA256 "${file}" found)
		if(found STREQUAL hash)
			return()
		endif()
	endif()
	message(STATUS "husk: fetching ${url}")
	file(DOWNLOAD "${url}" "${file}" EXPECTED_HASH SHA256=${hash} STATUS status)
	list(GET status 0 code)
	if(NOT code EQUAL 0)
		message(FATAL_ERROR "husk: fetching ${url} failed (${status})")
	endif()
endfunction()

# Provides libclang to the kernel tool: the library at HUSK_LIBCLANG,
# else the pinned archive for the host. Sets in the caller's scope
# HUSK_LIBCLANG_PATH, the library the tool loads, and
# HUSK_LIBCLANG_INCLUDE_DIR, the directory holding clang-c/Index.h.
function(husk_toolchain_libclang)
	set(dir "${HUSK_TOOLCHAIN_DIR}/libclang-${HUSK_LIBCLANG_VERSION}")
	set(HUSK_LIBCLANG_INCLUDE_DIR "${dir}/include" PARENT_SCOPE)
	set(headers "https://raw.githubusercontent.com/llvm/llvm-project")
	set(headers "${headers}/llvmorg-${HUSK_LIBCLANG_VERSION}/clang/include/clang-c")
	foreach(header
			"BuildSystem.h 86499535ba7be756f76a2afdbe9249aed6ee85229c76832fd5db17480d7f1bf2"
			"CXDiagnostic.h 38ebaab016fd4faf9df6d2fc0c7e8dfffd8ae1740ae9126c077063a453b90afe"
			"CXErrorCode.h fbcc4225b3dd36e6cb1a90d26472522ccd9fe3d78e65b99d820181c9a624539b"
			"CXFile.h 5c23551b7a08863501c992bda30d4fcc1b928a6881eca693a82f17b11a739e3c"
			"CXSourceLocation.h e7933d26e763a579dddbd3bf20955433909ee24181206b2be0961d4179ac7eb9"
			"CXString.h f71944bf92e5dedc1541aa9bc741f32bfa2e4e9700c0fd283380f3eb1c1b7b66"
			"ExternC.h d64d9d58750dc7d240a8c35b3192d8801672200f3df3d6417695ae5e59c12cbc"
			"Index.h 15bcd5f87222fcdedb9e29668597ddf427f7de447a255858a9c7be4ce2145186"
			"Platform.h db1d532d5337b1e9087dcfd8fcec2e37fa257c362a26174c57fda2ae4a5e58aa")
		string(REPLACE " " ";" header "${header}")
		list(GET header 0 name)
		list(GET header 1 hash)
		_husk_fetch("${headers}/${name}" ${hash} "${dir}/include/clang-c/${name}")
	endforeach()

	if(HUSK_LIBCLANG)
		if(NOT EXISTS "${HUSK_LIBCLANG}")
			message(FATAL_ERROR "husk: no library at HUSK_LIBCLANG (${HUSK_LIBCLANG})")
		endif()
		set(HUSK_LIBCLANG_PATH "${HUSK_LIBCLANG}" PARENT_SCOPE)
		return()
	endif()

	string(TOLOWER "${CMAKE_HOST_SYSTEM_PROCESSOR}" processor)
	if(processor MATCHES "arm64|aarch64")
		set(arch arm64)
	else()
		set(arch x86_64)
	endif()
	set(library libclang.so)
	if(CMAKE_HOST_APPLE)
		set(library libclang.dylib)
		if(arch STREQUAL arm64)
			set(archive 4b/49/f5e3e7e1419872b69f6f5e82ba56e33955a74bd537d8a1f5f1eff2f3668a/libclang-18.1.1-1-py2.py3-none-macosx_11_0_arm64.whl)
			set(hash 0b2e143f0fac830156feb56f9231ff8338c20aecfe72b4ffe96f19e5a1dbb69a)
		else()
			set(archive e2/e5/fc61bbded91a8830ccce94c5294ecd6e88e496cc85f6704bf350c0634b70/libclang-18.1.1-py2.py3-none-macosx_10_9_x86_64.whl)
			set(hash 6f14c3f194704e5d09769108f03185fce7acaf1d1ae4bbb2f30a72c2400cb7c5)
		endif()
	elseif(CMAKE_HOST_WIN32)
		set(library libclang.dll)
		if(arch STREQUAL arm64)
			set(archive 71/cf/e01dc4cc79779cd82d77888a88ae2fa424d93b445ad4f6c02bfc18335b70/libclang-18.1.1-py2.py3-none-win_arm64.whl)
			set(hash 3f0e1f49f04d3cd198985fea0511576b0aee16f9ff0e0f0cad7f9c57ec3c20e8)
		else()
			set(archive 0b/2d/3f480b1e1d31eb3d6de5e3ef641954e5c67430d5ac93b7fa7e07589576c7/libclang-18.1.1-py2.py3-none-win_amd64.whl)
			set(hash 4dd2d3b82fab35e2bf9ca717d7b63ac990a3519c7e312f19fa8e86dcc712f7fb)
		endif()
	elseif(arch STREQUAL arm64)
		set(archive 3c/3d/f0ac1150280d8d20d059608cf2d5ff61b7c3b7f7bcf9c0f425ab92df769a/libclang-18.1.1-py2.py3-none-manylinux2014_aarch64.whl)
		set(hash 54dda940a4a0491a9d1532bf071ea3ef26e6dbaf03b5000ed94dd7174e8f9592)
	else()
		set(archive 1d/fc/716c1e62e512ef1c160e7984a73a5fc7df45166f2ff3f254e71c58076f7c/libclang-18.1.1-py2.py3-none-manylinux2010_x86_64.whl)
		set(hash c533091d8a3bbf7460a00cb6c1a71da93bffe148f172c7d03b1c31fbf8aa2a0b)
	endif()

	set(path "${dir}/libclang-${HUSK_LIBCLANG_VERSION}.data/platlib/clang/native/${library}")
	if(NOT EXISTS "${path}")
		_husk_fetch("https://files.pythonhosted.org/packages/${archive}" ${hash} "${dir}/archive.zip")
		file(ARCHIVE_EXTRACT INPUT "${dir}/archive.zip" DESTINATION "${dir}")
		file(REMOVE "${dir}/archive.zip")
	endif()
	set(HUSK_LIBCLANG_PATH "${path}" PARENT_SCOPE)
endfunction()
