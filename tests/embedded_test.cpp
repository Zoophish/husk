/* Runs an embedded program end to end: the vec_ops kernel dispatched
   through its generated descriptor, with no program directory set, so
   the include must have been resolved at build time. */

#include "husk/husk.hpp"
#include "husk_programs.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

int main()
{
	husk::Runtime runtime;
	std::unique_ptr<husk::Device> device(runtime.create_default_device());
	if (!device) {
		fprintf(stderr, "FAIL: no device\n");
		return 1;
	}

	constexpr unsigned N = 512;
	constexpr float SCALE = 3.0f;
	std::vector<float> a(N), b(N), out(N, 0.0f);
	for (unsigned i = 0; i < N; ++i) {
		a[i] = (float)i;
		b[i] = 2.0f;
	}

	if (!device->load_programs(husk_programs::table)) {
		fprintf(stderr, "FAIL: load_programs\n");
		return 1;
	}

	husk::Kernel scale_add = device->get_kernel(husk_programs::vec_ops, "vec_scale_add");
	if (!scale_add) {
		fprintf(stderr, "FAIL: get_kernel from embedded vec_ops\n");
		return 1;
	}

	husk::Buffer buf_a = device->write_buffer(a.data(), N * sizeof(float), husk::MemFlag::READ_ONLY);
	husk::Buffer buf_b = device->write_buffer(b.data(), N * sizeof(float), husk::MemFlag::READ_ONLY);
	husk::Buffer buf_out = device->create_buffer(N * sizeof(float), husk::MemFlag::READ_WRITE);

	const size_t global_size = N;
	if (!device->set_args(scale_add, buf_a, buf_b, buf_out, SCALE, N) ||
	    !device->run_kernel(scale_add, 1, &global_size, nullptr)) {
		fprintf(stderr, "FAIL: dispatch\n");
		return 1;
	}

	device->read_buffer(buf_out, out.data(), N * sizeof(float));
	device->finish();

	for (unsigned i = 0; i < N; ++i) {
		const float expected = a[i] * SCALE + b[i];
		if (std::fabs(out[i] - expected) > 1e-5f) {
			fprintf(stderr, "FAIL: out[%u] = %f, expected %f\n", i, out[i], expected);
			return 1;
		}
	}

	printf("ok\n");
	return 0;
}
