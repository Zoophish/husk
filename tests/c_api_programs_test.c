/* The C API, on programs loaded from a directory.

   c_api_test <cpu|gpu> <program directory> */

#include "husk/husk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_errors = 0;

static void count_errors(husk_log_level level, const char* message)
{
	fprintf(stderr, "husk: %s\n", message);
	g_errors += level == HUSK_LOG_ERROR;
}

static int fail(const char* what)
{
	fprintf(stderr, "FAIL: %s\n", what);
	return 1;
}

int main(int argc, char** argv)
{
	enum { N = 256 };
	const int gpu = argc > 1 && strcmp(argv[1], "gpu") == 0;
	husk_set_log_callback(count_errors);

	husk_runtime* runtime = husk_create_runtime();
	husk_device* device = NULL;
	for (int i = 0; i < husk_device_count(runtime) && !device; ++i) {
		const husk_device_info info = husk_get_device_info(runtime, i);
		if (gpu ? info.api != HUSK_API_NATIVE && info.api != HUSK_API_OPENCL : info.api == HUSK_API_NATIVE)
			device = husk_create_device(runtime, &info);
	}
	husk_destroy_runtime(runtime);   /* devices may outlive the runtime */
	if (!device || argc < 3)
		return fail("a device and a program directory");

	husk_set_program_directory(device, argv[2]);
	const husk_kernel kernel = husk_get_kernel(device, "dispatch", "scale_add");
	if (!kernel.id)
		return fail("kernel");

	float in[N], out[N];
	for (int i = 0; i < N; ++i)
		in[i] = (float)i;
	const float scale = 3.0f;
	const size_t n = N;
	const husk_stream queue = { 0 };
	const husk_buffer a = husk_write_buffer(device, in, sizeof(in), HUSK_MEM_READ_ONLY);
	const husk_buffer b = husk_create_buffer(device, sizeof(out), HUSK_MEM_READ_WRITE);
	if (!husk_set_buffer_arg(device, kernel, 0, a) ||
	    !husk_set_buffer_arg(device, kernel, 1, b) ||
	    !husk_set_arg(device, kernel, 2, &scale, sizeof(scale)) ||
	    !husk_run_kernel(device, kernel, 1, &n, NULL, NULL, queue))
		return fail("dispatch");
	husk_read_buffer(device, b, out, sizeof(out));
	for (int i = 0; i < N; ++i)
		if (out[i] != 4.0f * (float)i)
			return fail("values");
	if (g_errors)
		return fail("no errors");

	/* argument lists are read from the program directory too */
	const double wide = 3.0;
	if (husk_set_arg(device, kernel, 2, &wide, sizeof(wide)) || g_errors != 1)
		return fail("an argument of the wrong size is refused");

	const husk_device_info info = husk_device_info_of(device);
	if (info.share_alignment) {
		const size_t size = info.share_alignment > 4096 ? info.share_alignment : 4096;
		char* room = malloc(2 * size);
		char* memory = room + (size - (size_t)room % size) % size;
		const husk_buffer shared = husk_share_buffer(device, memory, size, HUSK_MEM_READ_WRITE);
		if (!shared.id || husk_host_pointer(device, shared) != memory)
			return fail("shared memory");
		husk_release_buffer(device, shared);
		free(room);
	}

	husk_release_buffer(device, a);
	husk_release_buffer(device, b);
	if (husk_total_allocated(device) != 0 || husk_device_failed(device))
		return fail("nothing left behind");
	husk_destroy_device(device);
	printf("ok\n");
	return 0;
}
