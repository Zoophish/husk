# husk

husk is a cross-platform build and runtime framework for heterogeneous compute kernels.

## Backends

| Backend | CMake option | Notes |
|---|---|---|
| Metal 4 | `HUSK_BACKEND_METAL` | macOS 26 or later |
| Metal 3 | `HUSK_BACKEND_METAL3` | Earlier versions of macOS |
| CUDA | `HUSK_BACKEND_CUDA` | |
| OpenCL 1.2 | `HUSK_BACKEND_OPENCL` | |
| Native | `HUSK_BACKEND_NATIVE` | Compiled with the host C++ compiler |
| ISPC | `HUSK_BACKEND_ISPC` | Vectorising SPMD compiler for CPUs |

## Kernel language

Kernels are written in a subset of
[C++ for OpenCL 2021](https://www.khronos.org/opencl/assets/CXX_for_OpenCL.html),
which is C++17 with the address spaces, vector types and built-in functions of
OpenCL C. Recursion, virtual functions, lambdas, exceptions and `double` are not
supported.

| Backend | Further restrictions |
|---|---|
| OpenCL | Kernels must also be valid OpenCL C 1.2 |
| ISPC | No class templates, `__local` variables or barriers |

## Extensions

Extensions are optional APIs that make hardware features and libraries accessible in
kernels.

| Extension | CMake option | Metal 4 | Metal 3 | CUDA | OpenCL | Native | ISPC |
|---|---|---|---|---|---|---|---|
| Ray tracing | `HUSK_EXT_RT` | Metal | Not supported | OptiX | Not supported | Embree 4<sup>†</sup> | Embree 4<sup>†</sup> |

<sup>†</sup> Requires `HUSK_RT_EMBREE` in CMake.

## Example

```c++
/* kernels/scale.husk */
template<typename T>
T scaled(T value, float factor) { return value * factor; }

__kernel void scale(__global float* data, const float factor)
{
	const uint i = get_global_id(0);
	data[i] = scaled(data[i], factor);
}
```

```cpp
#include <husk/husk.hpp>
#include "husk_programs.h"

husk::Runtime runtime;
husk::Device* device = runtime.create_default_device();
husk::Kernel scale = device->get_kernel(husk_programs::scale, "scale");

husk::Buffer data = device->write_buffer(values, bytes, husk::MemFlag::READ_WRITE);
device->set_args(scale, data, 2.0f);
device->run_kernel(scale, 1, &count, nullptr);
device->read_buffer(data, values, bytes);
```

## Installation

husk requires CMake 3.18 and a C++17 compiler. CMake downloads libclang at
configure time. Set `HUSK_LIBCLANG` to use an installed copy.

```cmake
set(HUSK_BACKEND_METAL ON)    # or another from the table above
set(HUSK_EXT_RT ON)           # optional: ray tracing

include(FetchContent)
FetchContent_Declare(husk
  GIT_REPOSITORY https://github.com/Zoophish/husk
  GIT_TAG master)
FetchContent_MakeAvailable(husk)

husk_add_programs(SOURCES kernels/scale.husk INCLUDE_DIRS kernels)
husk_embed_programs(my_app)
target_link_libraries(my_app PRIVATE husk)
```
