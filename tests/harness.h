#pragma once
/* Helpers for the kernel tests. */

#include "husk/husk.hpp"
#include "husk_programs.h"

#include <cstdio>
#include <string>
#include <vector>

using husk::Buffer;
using husk::Device;
using husk::Kernel;
using husk::MemFlag;

extern int g_failures;
extern std::string g_errors;   /* errors logged since the last check */

void expect(bool ok, const char* what);

/* Expects the last call to fail with an error containing text. */
void expect_error(bool accepted, const char* text);

template<typename T>
Buffer upload(Device& d, const std::vector<T>& data)
{
	return d.write_buffer(data.data(), data.size() * sizeof(T), MemFlag::READ_WRITE);
}

/* Reads and releases a buffer. */
template<typename T>
std::vector<T> download(Device& d, Buffer buffer, size_t count)
{
	std::vector<T> out(count);
	d.read_buffer(buffer, out.data(), count * sizeof(T));
	d.release_buffer(buffer);
	return out;
}

struct alignas(16) Float3 { float x, y, z; };
struct alignas(8) Uint2 { uint32_t x, y; };

/* ray_test.cpp */
void test_rays(Device& d);
void test_rays_refused(Device& d);
