# husk

A small build and runtime framework for heterogeneous compute kernels.

## Features

- OpenCL 1.2, Metal, and Vulkan (WIP) backends
- Runtime backend switching
- Embedded kernels in bin
- C++17 and C99 API

## Requirements

C++17 and CMake.

An OpenCL runtime is required for the OpenCL backend. Compiling programs to SPIR-V additionally requires clang and the SPIRV-LLVM-Translator (`llvm-spirv`). Precompiling Metal programs to metallibs requires the Metal offline toolchain.

Backends are enabled at configure time with `HUSK_BACKEND_OPENCL`
(default ON) and `HUSK_BACKEND_METAL` (macOS, default OFF); a build may
enable both and select a device at runtime.

## Usage

### CMake Setup
```cmake
# fetch the repository
include(FetchContent)
FetchContent_Declare(
  husk
  GIT_REPOSITORY https://github.com/Zoophish/husk
  GIT_TAG master
)
FetchContent_MakeAvailable(husk)
target_link_libraries(my_project PRIVATE husk)

set(HUSK_BACKEND_OPENCL ON)
set(HUSK_BACKEND_METAL ON)

# glob the kernel sources
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS kernels/*.cl)
husk_add_programs(SOURCES ${KERNEL_SOURCES} INCLUDE_DIRS kernels)
husk_embed_programs(my_project)
```

or add husk to a project as a subdirectory (submodule) and link the
target:

```cmake
add_subdirectory(external/husk)
target_link_libraries(my_app PRIVATE husk)
```

### Example
```cpp
husk::Runtime runtime;

for (int i = 0; i < runtime.device_count(); ++i) {
	const husk::DeviceInfo& info = runtime.device(i);
	printf("%s (%s, %u compute units, %zu MB)\n",
		info.name, info.vendor, info.compute_units,
		info.global_mem_bytes >> 20);
}

husk::Device* device = runtime.create_default_device();  /* caller owns */

device->set_program_directory("path/to/kernels");
husk::Kernel k = device->get_kernel("my_program", "my_kernel");

husk::Buffer in  = device->write_buffer(data, bytes, husk::MemFlag::READ_ONLY);
husk::Buffer out = device->create_buffer(bytes, husk::MemFlag::READ_WRITE);

device->set_args(k, in, out, count);
device->run_kernel(k, 1, &global_size, nullptr);
device->read_buffer(out, results, bytes);

delete device;
```

### C99 Example

```c
husk_runtime* runtime = husk_create_runtime();
husk_device* device = husk_create_default_device(runtime, HUSK_DEVICE_GPU);
husk_destroy_runtime(runtime);

husk_set_program_directory(device, "path/to/kernels");
husk_kernel k = husk_get_kernel(device, "my_program", "my_kernel");

husk_buffer in  = husk_write_buffer(device, data, bytes, HUSK_MEM_READ_ONLY);
husk_buffer out = husk_create_buffer(device, bytes, HUSK_MEM_READ_WRITE);

husk_set_buffer_arg(device, k, 0, in);
husk_set_buffer_arg(device, k, 1, out);
husk_set_arg(device, k, 2, &count, sizeof(count));

husk_run_kernel(device, k, 1, &global_size, NULL, NULL, (husk_stream){0});
husk_read_buffer(device, out, results, bytes);

husk_destroy_device(device);
```

### Streams

Dispatches run in order on a stream; the null stream is the default
queue. Across streams only events order work:

```cpp
husk::Stream stream = device->create_stream();
device->run_kernel(a, 1, &n, nullptr);                    /* null stream */
husk::Event e = device->record_event();
device->wait_event(stream, e);                            /* device-side */
device->run_kernel(b, 1, &n, nullptr, nullptr, stream);   /* runs after a */
device->release_event(e);
device->finish(stream);
device->release_stream(stream);
```

`event_complete()` polls an event from the host without blocking.

## Kernels

Kernel sources are written in a shared OpenCL C dialect with a thin translation to each active backend at build time.

**Example**   
```c
/* kernels/scale.cl */
__kernel void scale(__global float* data, const float factor)
{
	data[get_global_id(0)] *= factor;
}

/* Address-space qualifiers are required. Local memory is declared
   in the kernel body with a fixed size. */
__kernel void block_sum(__global const float* in, __global float* out)
{
	__local float tile[64];  /* run with a local size of 64 */
	const uint l = get_local_id(0);
	tile[l] = in[get_global_id(0)];
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint s = get_local_size(0) / 2; s > 0; s >>= 1) {
		if (l < s)
			tile[l] += tile[l + s];
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	if (l == 0)
		out[get_group_id(0)] = tile[0];
}
```

**Overview**   
| | |
|---|---|
| Address spaces | `__global` `__constant` `__local` `__private` (always explicit) |
| Work-item queries | `get_global_id` `get_local_id` `get_group_id` `get_local_size` |
| Synchronisation | `barrier(CLK_LOCAL_MEM_FENCE)` `barrier(CLK_GLOBAL_MEM_FENCE)` |
| Atomics | `atomic_inc` `atomic_add` `atomic_or` |
| Vector types | `floatN` `intN` `uintN` `halfN` ... with constructor-style `floatN(...)` literals |
| Local memory | fixed-size `__local` arrays in the kernel body |
| Device pointers | never null; not-found lookups return offsets with a sentinel |

## Programs

A program is one compilation unit: a top-level `.cl` source (plus
whatever it includes) that yields one or more kernels. A `Device`
accepts programs four ways.

### Embedded

```cmake
husk_add_program(scale SOURCE kernels/scale.cl INCLUDE_DIRS kernels)
husk_embed_programs(my_app)
```

```cpp
#include "husk_programs.h"

husk::Kernel k = device->get_kernel(husk_programs::scale, "scale");
```

Declared sources are built into the target with their includes
resolved, and the generated `husk_programs.h` provides one descriptor
per program. The resulting binary needs no kernel files at runtime.
Programs build on first use;
`load_programs(husk_programs::table)` builds everything up front and
applies the program directory configured with `HUSK_PROGRAM_DIRECTORY`
(see Directory below). `HUSK_EMBED_PROGRAMS=OFF` skips embedding the
sources for builds that only load from a directory.

A list of sources can be declared at once — every `.cl` defining a
`__kernel` entry point becomes a program named by its file stem, and
include-only `.cl` libraries are skipped:

```cmake
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS kernels/*.cl)
husk_add_programs(SOURCES ${KERNEL_SOURCES} INCLUDE_DIRS kernels)
husk_embed_programs(my_app)
```

### Directory

```cpp
device->set_program_directory("kernels");  /* relative to the module's directory */

husk::Kernel k = device->get_kernel("scale", "scale");
```

Loads `kernels/scale.cl` on first request, compiling with the
directory on the include path. Setting `HUSK_PROGRAM_DIRECTORY` in
CMake selects this behaviour without any host code:
`load_programs(husk_programs::table)` applies the configured
directory, so a development build reads installed sources and a build
configured with it empty uses the embedded programs. A compiled device binary is cached
beside the source and reused while newer than every `.cl` and `.h` in
the directory. When a program directory is set, its sources take
precedence over embedded programs of the same name, so kernel sources
can be edited during development without rebuilding the binary.

### Runtime source

```cpp
const char* source =
	"__kernel void scale(__global float* data, const float factor)"
	"{ data[get_global_id(0)] *= factor; }";

device->compile_program("scale", source);
husk::Kernel k = device->get_kernel("scale", "scale");
```

The string must be self-contained; there is no include resolution.
Requires `DeviceInfo::can_compile_source`.

### Intermediate language

```cpp
device->load_program_il("scale", spirv_bytes, spirv_size);
husk::Kernel k = device->get_kernel("scale", "scale");
```

Builds from a SPIR-V binary (or metallib on Metal). Requires
`DeviceInfo::supports_il`.

---

`tools/clcheck.c` is a standalone tool that compiles one `.cl` file
offline and prints the build log on failure.

## Planned

- Packaging modes for embedded programs (minified source, SPIR-V,
  metallib where a toolchain exists); at load the runtime selects a
  representation the device accepts. `ProgramDesc` already carries the
  IL fields.
- Vulkan backend (SPIR-V via clspv; toolchain bootstrap in
  `cmake/husk_toolchains.cmake`).
- Mapped and non-blocking buffer transfers.
- Multiple devices, with explicit inter-device transfers.
