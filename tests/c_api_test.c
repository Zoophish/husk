#include "husk/husk.h"

#include <math.h>
#include <stdio.h>

static const char* SOURCE_OPENCL =
	"__kernel void scale(__global float* data, const float factor)\n"
	"{ data[get_global_id(0)] *= factor; }\n";

static const char* SOURCE_MSL =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"kernel void scale(device float* data, constant float& factor,\n"
	"                  uint3 gid [[thread_position_in_grid]])\n"
	"{ data[gid.x] *= factor; }\n";

int main(void)
{
	husk_runtime* runtime = husk_create_runtime();

	for (int i = 0; i < husk_device_count(runtime); ++i) {
		const husk_device_info info = husk_get_device_info(runtime, i);
		printf("  [%d] %s (%s)\n", info.enum_index, info.name, info.vendor);
	}

	husk_device* device = husk_create_default_device(runtime, HUSK_DEVICE_GPU);
	husk_destroy_runtime(runtime);  /* devices may outlive the runtime */
	if (!device) {
		fprintf(stderr, "FAIL: no device\n");
		return 1;
	}
	const husk_device_info info = husk_device_info_of(device);
	printf("using: %s\n", info.name);
	if (!info.can_compile_source) {
		printf("skipping (no device compiler)\n");
		husk_destroy_device(device);
		return 0;
	}

	enum { N = 256 };
	const float FACTOR = 3.0f;
	float data[N], out[N];
	for (int i = 0; i < N; ++i)
		data[i] = (float)i;

	const char* source = info.api == HUSK_API_METAL ? SOURCE_MSL : SOURCE_OPENCL;
	if (!husk_compile_program(device, "scale", source)) {
		fprintf(stderr, "FAIL: compile_program\n");
		return 1;
	}
	husk_kernel kernel = husk_get_kernel(device, "scale", "scale");
	if (!kernel.id) {
		fprintf(stderr, "FAIL: get_kernel\n");
		return 1;
	}

	husk_buffer buf = husk_write_buffer(device, data, sizeof(data), HUSK_MEM_READ_WRITE);
	if (!buf.id ||
	    !husk_set_buffer_arg(device, kernel, 0, buf) ||
	    !husk_set_arg(device, kernel, 1, &FACTOR, sizeof(FACTOR))) {
		fprintf(stderr, "FAIL: buffer or args\n");
		return 1;
	}

	const size_t global_size = N;
	if (!husk_run_kernel(device, kernel, 1, &global_size, NULL, NULL, (husk_stream){0})) {
		fprintf(stderr, "FAIL: run_kernel\n");
		return 1;
	}
	husk_read_buffer(device, buf, out, sizeof(out));

	for (int i = 0; i < N; ++i) {
		if (fabsf(out[i] - data[i] * FACTOR) > 1e-5f) {
			fprintf(stderr, "FAIL: out[%d] = %f, expected %f\n",
				i, out[i], data[i] * FACTOR);
			return 1;
		}
	}

	husk_release_buffer(device, buf);
	if (husk_total_allocated(device) != 0) {
		fprintf(stderr, "FAIL: total_allocated() != 0 after release\n");
		return 1;
	}
	husk_destroy_device(device);

	printf("ok\n");
	return 0;
}
