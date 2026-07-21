/*
 * Offline OpenCL compile check: builds one .cl file against the platform
 * compiler and prints the build log on failure. Catches kernel-side
 * errors (signature drift across .cl files, syntax slips) at build time
 * instead of at first dispatch.
 *
 * Build:
 *   macOS:  cc -O0 -o clcheck clcheck.c -framework OpenCL
 *   else:   cc -O0 -o clcheck clcheck.c -lOpenCL
 */
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: clcheck <file.cl> <include_dir>\n");
		return 2;
	}

	FILE* f = fopen(argv[1], "rb");
	if (!f) {
		perror(argv[1]);
		return 2;
	}
	fseek(f, 0, SEEK_END);
	const long len = ftell(f);
	fseek(f, 0, SEEK_SET);
	char* src = malloc((size_t)len + 1);
	if (fread(src, 1, (size_t)len, f) != (size_t)len) {
		fprintf(stderr, "clcheck: short read on %s\n", argv[1]);
		return 2;
	}
	src[len] = 0;
	fclose(f);

	cl_platform_id platform;
	cl_device_id device;
	if (clGetPlatformIDs(1, &platform, NULL) != CL_SUCCESS) {
		fprintf(stderr, "clcheck: no OpenCL platform\n");
		return 2;
	}
	if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL) != CL_SUCCESS &&
	    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL) != CL_SUCCESS) {
		fprintf(stderr, "clcheck: no OpenCL device\n");
		return 2;
	}

	cl_int err;
	cl_context ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
	const char* srcs[1] = { src };
	cl_program prog = clCreateProgramWithSource(ctx, 1, srcs, NULL, &err);

	char options[1024];
	snprintf(options, sizeof(options), "-I %s", argv[2]);
	err = clBuildProgram(prog, 1, &device, options, NULL, NULL);

	if (err != CL_SUCCESS) {
		size_t log_size = 0;
		clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
		char* log = malloc(log_size + 1);
		clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
		log[log_size] = 0;
		fprintf(stderr, "%s\nFAILED (%d)\n", log, err);
		return 1;
	}
	printf("ok\n");
	return 0;
}
