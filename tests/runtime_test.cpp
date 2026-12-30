#include "husk/husk.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

static void quiet_errors_off(husk::LogLevel level, const char* message)
{
	fprintf(stderr, "husk %s: %s\n", level == husk::LogLevel::ERROR ? "error" : "info", message);
}

static const char* type_name(husk::DeviceType type)
{
	switch (type) {
		case husk::DeviceType::GPU: return "GPU";
		case husk::DeviceType::CPU: return "CPU";
		default: return "OTHER";
	}
}

/* compile_program takes the backend's native source language */
static const char* RUNTIME_SOURCE_OPENCL = R"(
__kernel void negate(__global float* data, const uint n)
{
	const uint i = get_global_id(0);
	if (i < n)
		data[i] = -data[i];
}
)";

static const char* RUNTIME_SOURCE_MSL = R"(
#include <metal_stdlib>
using namespace metal;
kernel void negate(device float* data, constant uint& n,
                   uint3 gid [[thread_position_in_grid]])
{
	if (gid.x < n)
		data[gid.x] = -data[gid.x];
}
)";

int main()
{
	husk::Runtime runtime;

	printf("devices:\n");
	for (int i = 0; i < runtime.device_count(); ++i) {
		const husk::DeviceInfo& info = runtime.device(i);
		printf("  [%d] %-5s %s | %s | %s | %u CU, %.1f GB, %.1f GB max alloc%s%s%s\n",
			info.enum_index, type_name(info.type), info.name,
			info.vendor, info.version, info.compute_units,
			(double)info.global_mem_bytes / (1024.0 * 1024.0 * 1024.0),
			(double)info.max_alloc_bytes / (1024.0 * 1024.0 * 1024.0),
			info.unified_memory ? ", unified" : "",
			info.supports_il ? ", il" : "",
			info.can_compile_source ? ", compiler" : "");
	}

	std::unique_ptr<husk::Device> device(runtime.create_default_device());
	if (!device) {
		fprintf(stderr, "FAIL: no device\n");
		return 1;
	}
	printf("using: %s\n", device->info().name);

	constexpr unsigned N = 1024;
	constexpr float SCALE = 2.0f;
	std::vector<float> a(N), b(N), out(N, 0.0f);
	for (unsigned i = 0; i < N; ++i) {
		a[i] = (float)i;
		b[i] = 1.0f;
	}

	/* Directory-loaded program (exercises include + binary cache). */
	device->set_program_directory(HUSK_TEST_KERNEL_DIR);
	husk::Kernel scale_add = device->get_kernel("vec_ops", "vec_scale_add");
	if (!scale_add) {
		fprintf(stderr, "FAIL: get_kernel(vec_ops, vec_scale_add)\n");
		return 1;
	}
	if (device->get_kernel("vec_ops", "vec_scale_add").id != scale_add.id) {
		fprintf(stderr, "FAIL: repeated get_kernel returned a different handle\n");
		return 1;
	}

	/* Async write batched then synchronised once. */
	husk::Buffer buf_a = device->create_buffer(N * sizeof(float), husk::MemFlag::READ_ONLY);
	if (!buf_a || !device->update_buffer_async(buf_a, a.data(), N * sizeof(float), 0)) {
		fprintf(stderr, "FAIL: update_buffer_async\n");
		return 1;
	}
	device->finish();
	husk::Buffer buf_b = device->write_buffer(b.data(), N * sizeof(float), husk::MemFlag::READ_ONLY);
	husk::Buffer buf_out = device->create_buffer(N * sizeof(float), husk::MemFlag::READ_WRITE);
	if (!buf_a || !buf_b || !buf_out) {
		fprintf(stderr, "FAIL: buffer creation\n");
		return 1;
	}

	if (!device->set_args(scale_add, buf_a, buf_b, buf_out, SCALE, N)) {
		fprintf(stderr, "FAIL: set_args(vec_scale_add)\n");
		return 1;
	}
	const size_t global_size = N;
	if (!device->run_kernel(scale_add, 1, &global_size, nullptr)) {
		fprintf(stderr, "FAIL: run_kernel(vec_scale_add)\n");
		return 1;
	}

	/* Runtime-compiled program on the same data. */
	if (device->info().can_compile_source) {
		const char* runtime_source = device->info().api == husk::Api::METAL
			? RUNTIME_SOURCE_MSL : RUNTIME_SOURCE_OPENCL;
		if (!device->compile_program("negate_src", runtime_source)) {
			fprintf(stderr, "FAIL: compile_program\n");
			return 1;
		}
		husk::Kernel negate = device->get_kernel("negate_src", "negate");
		if (!negate || !device->set_args(negate, buf_out, N) ||
		    !device->run_kernel(negate, 1, &global_size, nullptr)) {
			fprintf(stderr, "FAIL: runtime-compiled dispatch\n");
			return 1;
		}
	} else {
		printf("skipping runtime-compile test (no device compiler)\n");
	}

	/* Read back through a device-side copy so copy_buffer is covered.
	   The source is kernel output, so synchronise before copying. */
	device->finish();
	husk::Buffer buf_copy = device->create_buffer(N * sizeof(float), husk::MemFlag::READ_WRITE);
	if (!device->copy_buffer(buf_out, buf_copy, N * sizeof(float))) {
		fprintf(stderr, "FAIL: copy_buffer\n");
		return 1;
	}
	device->finish();
	device->read_buffer(buf_copy, out.data(), N * sizeof(float));
	device->release_buffer(buf_copy);

	const float sign = device->info().can_compile_source ? -1.0f : 1.0f;
	for (unsigned i = 0; i < N; ++i) {
		const float expected = sign * (a[i] * SCALE + b[i]);
		if (std::fabs(out[i] - expected) > 1e-5f) {
			fprintf(stderr, "FAIL: out[%u] = %f, expected %f\n", i, out[i], expected);
			return 1;
		}
	}

	device->release_buffer(buf_a);
	device->release_buffer(buf_b);
	device->release_buffer(buf_out);
	if (device->total_allocated() != 0) {
		fprintf(stderr, "FAIL: total_allocated() = %zu after release\n",
			device->total_allocated());
		return 1;
	}

	/* A stale handle must fail resolution, not alias a reused slot. */
	husk::Buffer stale = device->create_buffer(64, husk::MemFlag::READ_WRITE);
	device->release_buffer(stale);
	husk::Buffer reused = device->create_buffer(64, husk::MemFlag::READ_WRITE);
	float dummy[16] = {};
	husk::set_log_callback(nullptr);  /* the next call fails on purpose */
	const bool stale_accepted = device->update_buffer(stale, dummy, sizeof(dummy), 0);
	husk::set_log_callback(quiet_errors_off);
	if (stale_accepted || !device->update_buffer(reused, dummy, sizeof(dummy), 0)) {
		fprintf(stderr, "FAIL: stale handle accepted, or reused slot rejected\n");
		return 1;
	}
	device->release_buffer(reused);

	printf("ok\n");
	return 0;
}
