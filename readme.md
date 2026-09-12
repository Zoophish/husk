# husk

A cross-platform build and runtime framework for compute kernels.

## Features

- OpenCL 1.2, Metal, CUDA, and Vulkan (WIP) backends
- Runtime backend switching
- Single-source kernels in portable OpenCL C
- Program pre-compilation and hot reload
- Extensions (Hardware RT)
- Profiling
- C++17 and C99 API

## Requirements

A C++17 compiler and CMake. Husk fetches and builds the required
toolchains and runtimes.

## Setup

```cmake
# select backends
set(HUSK_BACKEND_OPENCL ON)
set(HUSK_BACKEND_METAL ON)
# hot reload kernel sources from this directory
set(HUSK_PROGRAM_DIRECTORY "kernels")
# build kernels with profiling counters
set(HUSK_PROFILE OFF)

include(FetchContent)
FetchContent_Declare(husk
  GIT_REPOSITORY https://github.com/Zoophish/husk
  GIT_TAG master)
FetchContent_MakeAvailable(husk)          # or add_subdirectory(external/husk)
target_link_libraries(my_app PRIVATE husk)

# glob the kernel sources
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS kernels/*.cl)
husk_add_programs(SOURCES ${KERNEL_SOURCES} INCLUDE_DIRS kernels)
# Metal-only code: kernels/msl/<path> replaces kernels/<path> in Metal translations
husk_native_includes(msl kernels/msl)
husk_embed_programs(my_app)
```

## Usage

```cpp
#include "husk_programs.h"  /* programs embedded at build time */

husk::Runtime runtime;
husk::Device* device = runtime.create_default_device();

husk::Kernel k = device->get_kernel(husk_programs::scale, "scale");

husk::Buffer in  = device->write_buffer(data, bytes, husk::MemFlag::READ_ONLY);
husk::Buffer out = device->create_buffer(bytes, husk::MemFlag::READ_WRITE);

device->set_args(k, in, out, count);
device->run_kernel(k, 1, &global_size, nullptr);
device->read_buffer(out, results, bytes);

delete device;
```

In C:

```c
husk_runtime* runtime = husk_create_runtime();
husk_device* device = husk_create_default_device(runtime, HUSK_DEVICE_GPU);
husk_destroy_runtime(runtime);

husk_set_program_directory(device, "kernels");
husk_kernel k = husk_get_kernel(device, "scale", "scale");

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

Dispatches run in order on a stream. Without a stream argument they
run on the default stream. Across streams, events order work:

```cpp
husk::Stream stream = device->create_stream();
device->run_kernel(a, 1, &n, nullptr);                    /* default stream */
husk::Event e = device->record_event();
device->wait_event(stream, e);                            /* device-side */
device->run_kernel(b, 1, &n, nullptr, nullptr, stream);   /* runs after a */
device->release_event(e);
device->finish(stream);
device->release_stream(stream);
```

`event_complete()` polls an event from the host without blocking.

## Kernels

Kernels are written in a dialect similar to OpenCL C that keeps the
sources portable:

```c
/* kernels/scale.cl */
__kernel void scale(__global float* data, const float factor)
{
	data[get_global_id(0)] *= factor;
}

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

Conventions:

- every pointer carries an explicit address-space qualifier
- vector literals use the constructor form
- a header shared with the host tests `HUSK_KERNEL`, which every
  backend defines for kernel code
- device pointers are always valid, so lookups that can miss return
  an offset with a sentinel value


<details>
<summary>Primitives</summary>

| | |
|---|---|
| Address spaces | `__global` `__constant` `__local` `__private` |
| Work-item queries | `get_global_id` `get_local_id` `get_group_id` `get_local_size` |
| Synchronisation | `barrier(CLK_LOCAL_MEM_FENCE)` `barrier(CLK_GLOBAL_MEM_FENCE)` |
| Atomics (32-bit) | `atomic_inc` `atomic_add` `atomic_or` `atomic_min` |
| Sub-groups | `sub_group_reduce_add` (Metal and CUDA, which define `HUSK_HAVE_SUB_GROUPS`) |
| Vector constructors | `float2` `float3` `float4` `int4` |
| Half storage | `vload_half` `vstore_half` |
| Bit casts | `as_float` `as_uint` |
| Local memory | fixed-size `__local` arrays in the kernel body |

</details>

### Sparse buffers

Husk supports virtual memory for device buffers. A sparse buffer
reserves an address range without storage; storage is then committed
to the range in chunks as data arrives and released once it is no
longer required. The range keeps its address for its whole lifetime,
so kernels treat it as an ordinary buffer regardless of which chunks
are currently backed by physical memory.

```cpp
husk::Buffer pool = device->reserve_buffer(64ull << 30, husk::MemFlag::READ_WRITE);
device->commit_buffer(pool, 0, device->info().sparse_chunk_bytes);
```

## Programs

A `Device` accepts programs four ways:

```cpp
device->get_kernel(husk_programs::scale, "scale");      /* embedded */
device->set_program_directory("kernels");               /* directory */
device->compile_program("scale", source_string);        /* runtime source */
device->load_program_il("scale", il_bytes, size);       /* intermediate language */
```

Programs build on first use, or all up front with `load_programs()`.
Directory sources take precedence over embedded programs of the same
name and recompile when edited.

## Profiling

Husk supports dispatch timing and kernel work counters.

Dispatch timing:

```cpp
device->set_dispatch_profiling(true);

/* ... dispatch as normal ... */

husk::DispatchRecord records[256];
int n = device->drain_dispatch_records(records, 256);
```

Work counters are compiled in with `HUSK_PROFILE=ON`. Kernel code
adds counts into numbered zones with `HUSK_PROF_ADD`:

```c
__kernel void solve(__global float* data, const uint n)
{
	uint iters = 0;
	/* ... work loop ... */
	HUSK_PROF_ADD(ZONE_ITERS, iters);
}
```

The host reads the zone totals back with `drain_profile_counters()`.

Environment variables:

- `HUSK_GPU_LOG=1` logs every dispatch as it completes
- `HUSK_PROF_DUMP=<path>` writes everything drained to a text file
  with a per-kernel summary at the end. The file is replaced each run
