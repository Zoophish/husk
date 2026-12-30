/* Runs the test kernels on one type of device. Compares the results with
   known values and with the native backend.

   kernel_test <cpu|ispc|gpu> [test]... */

#include "harness.h"
#include "../src/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>

int g_failures = 0;
std::string g_errors;

void expect(bool ok, const char* what)
{
	if (ok) return;
	fprintf(stderr, "FAIL: %s\n", what);
	g_failures++;
}

static void log(husk::LogLevel level, const char* message)
{
	fprintf(stderr, "husk: %s\n", message);
	if (level == husk::LogLevel::ERROR)
		g_errors += std::string(message) + "\n";
}

void expect_error(bool accepted, const char* text)
{
	if (accepted || g_errors.find(text) == std::string::npos) {
		fprintf(stderr, "FAIL: expected an error with '%s', got '%s'\n", text, g_errors.c_str());
		g_failures++;
	}
	g_errors.clear();
}

struct Point {
	Float3 position;
	float weight;
	Uint2 cell;
};

static void test_ids(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::basics, "ids");
	const Uint2 size = { 37, 11 };
	const size_t global[2] = { size.x, size.y }, local[2] = { 8, 4 }, offset[2] = { 0, 0 };
	const Buffer out = d.create_buffer(size.x * size.y * 16, MemFlag::READ_WRITE);
	expect(d.set_args(k, out, size) && d.run_kernel(k, 2, global, local, offset), "ids: dispatch");
	const auto ids = download<uint32_t>(d, out, size.x * size.y * 4);
	bool ok = true;
	for (uint32_t y = 0; y < size.y; ++y) {
		for (uint32_t x = 0; x < size.x; ++x) {
			const uint32_t* id = &ids[4 * (x + size.x * y)];
			const uint32_t width = std::min(8u, size.x - x / 8 * 8);
			const uint32_t height = std::min(4u, size.y - y / 4 * 4);
			ok = ok && id[0] == x + 1000 * y && id[1] == x % 8 + 1000 * (y % 4) &&
				id[2] == x / 8 + 1000 * (y / 4) && id[3] == width + 1000 * height;
		}
	}
	expect(ok, "ids: values");
}

static void test_arguments(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::groups, "arguments");
	std::vector<Point> points(100);
	for (size_t i = 0; i < points.size(); ++i)
		points[i] = { { (float)i, 1.0f, -(float)i }, 0.5f, { (uint32_t)i, 7 } };
	const Point bias = { { 1.0f, 2.0f, 3.0f }, 4.0f, { 5, 6 } };
	const uint32_t count = 90;
	const size_t global = 60, offset = 40;
	const Buffer in = upload(d, points), out = upload(d, points);

	expect(d.set_args(k, in, 2.0f, bias, out, count) &&
		d.run_kernel(k, 1, &global, nullptr, &offset), "arguments: dispatch");
	d.release_buffer(in);   /* the device may still be using it */
	const auto result = download<Point>(d, out, points.size());
	bool ok = true;
	for (size_t i = 0; i < points.size(); ++i) {
		const bool written = i >= offset && i < count;
		const float f = (float)i;
		ok = ok && result[i].position.x == (written ? 2 * f + 1 : f) &&
			result[i].position.z == (written ? -2 * f + 3 : -f) &&
			result[i].weight == (written ? 4.5f : 0.5f) &&
			result[i].cell.x == (uint32_t)i + (written ? 5 : 0);
	}
	expect(ok, "arguments: values");
}

static void test_groups(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::groups, "block_sum");
	std::vector<uint32_t> in(64 * 100);
	std::vector<uint32_t> sums(100);
	for (size_t i = 0; i < in.size(); ++i) {
		in[i] = (uint32_t)(i * 7919 % 1000);
		sums[i / 64] += in[i];
	}
	const size_t global = in.size(), local = 64;
	const Buffer input = upload(d, in), out = d.create_buffer(400, MemFlag::READ_WRITE);
	expect(d.set_args(k, input, out) && d.run_kernel(k, 1, &global, &local), "groups: dispatch");
	expect(download<uint32_t>(d, out, 100) == sums, "groups: sums");
	d.release_buffer(input);
}

/* Barriers, with partial groups at the end of the range. */
static void test_barriers(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::groups, "rotate");
	const struct { size_t global, local; } sizes[] = { { 64, 64 }, { 5000, 64 }, { 777, 1 }, { 300, 32 } };
	for (const auto& size : sizes) {
		const Buffer out = d.create_buffer(size.global * 4, MemFlag::READ_WRITE);
		expect(d.set_args(k, out) && d.run_kernel(k, 1, &size.global, &size.local), "barriers: dispatch");
		const auto values = download<uint32_t>(d, out, size.global);
		bool ok = true;
		for (size_t i = 0; i < size.global; ++i) {
			const size_t group = i / size.local * size.local;
			const size_t n = std::min(size.local, size.global - group);
			ok = ok && values[i] == group + (i - group + 5) % n;
		}
		expect(ok, "barriers: values");
	}

	if (d.info().api != husk::Api::NATIVE)
		return;
	const Kernel diverge = d.get_kernel(husk_programs::groups, "diverge");
	const size_t global = 256, local = 64;
	const Buffer out = d.create_buffer(global * 4, MemFlag::READ_WRITE);
	expect(d.set_args(diverge, out), "barriers: arguments");
	expect_error(d.run_kernel(diverge, 1, &global, &local), "waited at a barrier");
}

static void test_atomics(Device& d)
{
	const Kernel append = d.get_kernel(husk_programs::basics, "append_multiples");
	const size_t n = 6400, local = 64;
	const Buffer queue = d.create_buffer(n * 4, MemFlag::READ_WRITE);
	const Buffer length = d.create_buffer(4, MemFlag::READ_WRITE);
	expect(d.set_args(append, queue, length, 3u) && d.run_kernel(append, 1, &n, &local),
		"queue: dispatch");
	const uint32_t count = download<uint32_t>(d, length, 1)[0];
	auto items = download<uint32_t>(d, queue, n);
	expect(count == (n + 2) / 3, "queue: length");
	items.resize(std::min<size_t>(count, n));
	std::sort(items.begin(), items.end());
	bool ok = true;
	for (size_t i = 0; i < items.size(); ++i)
		ok = ok && items[i] == 3 * i;
	expect(ok, "queue: every item once");

	if (d.info().api == husk::Api::ISPC)
		return;   /* no __local variables */
	const Kernel atomics = d.get_kernel(husk_programs::groups, "atomics");
	const Buffer u = upload<uint32_t>(d, { 0, ~0u, 0, 0, 0xffffu, 0, 0 });
	const Buffer s = upload<int>(d, { 0, 0, -1000 });
	expect(d.set_args(atomics, u, s) && d.run_kernel(atomics, 1, &n, &local), "atomics: dispatch");
	const auto us = download<uint32_t>(d, u, 7);
	const auto ss = download<int>(d, s, 3);
	const uint32_t total = (uint32_t)(n * (n - 1) / 2);
	expect(us[0] == total && us[1] == 5 && us[2] == n - 1 && us[3] == ~0u && us[4] == 0 &&
		us[5] >= 1 && us[5] <= n && us[6] == n, "atomics: unsigned");
	expect(ss[0] == -(int)total && ss[1] == 1 - (int)n && ss[2] == (int)n - 11, "atomics: signed");
}

static std::vector<float> run_maths(Device& d, const husk::ProgramDesc& program,
                                    const std::vector<float>& in, size_t slots)
{
	const Kernel k = d.get_kernel(program, "maths");
	const size_t n = in.size();
	const Buffer input = upload(d, in), halves = d.create_buffer(2 * n, MemFlag::READ_WRITE);
	const Buffer out = d.create_buffer(n * slots * 4, MemFlag::READ_WRITE);
	expect(d.set_args(k, input, out, halves) && d.run_kernel(k, 1, &n, nullptr), "maths: dispatch");
	d.release_buffer(input);
	d.release_buffer(halves);
	return download<float>(d, out, n * slots);
}

/* Compares the built-in functions with the native backend. */
static void test_maths(Device& d, const husk::ProgramDesc& program, Device& reference,
                       float tolerance)
{
	constexpr size_t SLOTS = 48;
	std::vector<float> in;
	for (int i = -40; i < 40; ++i)
		in.push_back((float)i * 0.0731f + 0.003f);
	const auto a = run_maths(d, program, in, SLOTS);
	const auto b = run_maths(reference, husk_programs::maths, in, SLOTS);
	expect(std::fabs(b[SLOTS * 60 + 7] - std::sin(in[60])) < 1e-6f, "maths: the reference");
	for (size_t slot = 0; slot < SLOTS; ++slot) {
		float worst = 0.0f;
		for (size_t i = 0; i < in.size(); ++i) {
			const float x = a[i * SLOTS + slot], y = b[i * SLOTS + slot];
			worst = std::max(worst, std::fabs(x - y) / std::max(1.0f, std::fabs(y)));
			if (std::isnan(x) || std::isnan(y))
				worst = INFINITY;
		}
		if (worst > tolerance) {
			fprintf(stderr, "FAIL: maths: slot %zu differs by %g\n", slot, worst);
			g_failures++;
		}
	}
}

/* Invalid arguments and dispatch sizes. */
static void test_checks(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::groups, "arguments");
	const Buffer buffer = d.create_buffer(64, MemFlag::READ_WRITE);
	const size_t n = 1, huge = 1u << 20;
	unsigned index = 0;
	g_errors.clear();
	expect_error(d.set_arg(k, index, 1.0f), "'points', is a buffer of Point, not a value");
	index = 1;
	expect_error(d.set_mem_arg(k, index, buffer), "'scale', is a float, not a buffer");
	index = 1;
	expect_error(d.set_arg(k, index, 1.0), "'scale', is a float (4 bytes), but the value has 8");
	index = 5;
	expect_error(d.set_arg(k, index, 1.0f), "has 5 arguments");
	const Kernel scale = d.get_kernel(husk_programs::dispatch, "scale_add");
	expect_error(d.run_kernel(scale, 1, &n, nullptr), "argument 0, 'a', is not set");
	expect(d.set_args(scale, buffer, buffer, 1.0f), "checks: arguments");
	expect_error(d.run_kernel(scale, 1, &huge, &huge), "local size is 1048576 items");
	expect_error(d.run_kernel(scale, 4, &n, nullptr), "work_dim is 4");
	const size_t none = 0;
	expect(d.run_kernel(scale, 1, &none, nullptr), "checks: an empty grid runs nothing");
	const Buffer small = d.create_buffer(8, MemFlag::READ_WRITE);
	index = 0;
	expect_error(d.set_mem_arg(k, index, small), "is a buffer of Point (32 bytes each), but the buffer has 8");
	d.release_buffer(small);
	d.release_buffer(buffer);
	expect_error(d.run_kernel(scale, 1, &n, nullptr), "'a', is a buffer that has been released");
	index = 0;
	expect_error(d.set_mem_arg(k, index, buffer), "invalid buffer handle");
	expect_error((bool)d.get_kernel(husk_programs::basics, "missing"), "missing");
}

static void test_streams(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::dispatch, "scale_add");
	const size_t n = 1000;
	const Buffer a = upload(d, std::vector<float>(n, 1.0f));
	const Buffer b = d.create_buffer(n * 4, MemFlag::READ_WRITE);
	const husk::Stream stream = d.create_stream();
	expect(d.set_args(k, a, b, 2.0f) && d.run_kernel(k, 1, &n, nullptr), "streams: first");
	const husk::Event event = d.record_event();
	expect(d.wait_event(stream, event), "streams: wait");
	expect(d.set_args(k, b, a, 3.0f) && d.run_kernel(k, 1, &n, nullptr, nullptr, stream),
		"streams: second");
	d.finish(stream);
	expect(d.event_complete(event), "streams: event");
	d.release_event(event);
	d.release_stream(stream);
	const auto result = download<float>(d, a, n);
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok = ok && result[i] == (2.0f + (float)i) * 3.0f + (float)i;
	expect(ok, "streams: values");
	d.release_buffer(b);
	expect(d.total_allocated() == 0, "every buffer released");
}

/* A minimal dispatch. */
static void test_trivial(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::dispatch, "scale_add");
	const size_t n = 16;
	const Buffer a = upload(d, std::vector<float>(n, 1.0f));
	const Buffer out = d.create_buffer(n * 4, MemFlag::READ_WRITE);
	expect(d.set_args(k, a, out, 2.0f) && d.run_kernel(k, 1, &n, nullptr), "trivial: dispatch");
	const auto result = download<float>(d, out, n);
	expect(result[0] == 2.0f && result[15] == 17.0f, "trivial: values");
	d.release_buffer(a);
}

/* Releases buffers while queued work still uses them, and allocates new
   ones that may reuse the memory. */
static void test_lifetimes(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::dispatch, "scale_add");
	const size_t n = 1 << 14;
	const husk::Stream stream = d.create_stream();
	std::vector<Buffer> results;
	for (int i = 0; i < 12; ++i) {
		const Buffer a = upload(d, std::vector<float>(n, (float)i));
		const Buffer out = d.create_buffer(n * 4, MemFlag::READ_WRITE);
		expect(d.set_args(k, a, out, 2.0f) &&
			d.run_kernel(k, 1, &n, nullptr, nullptr, i % 2 ? stream : husk::Stream{}),
			"lifetimes: dispatch");
		d.release_buffer(a);
		results.push_back(out);
	}
	d.finish();
	bool ok = true;
	for (size_t i = 0; i < results.size(); ++i) {
		const auto values = download<float>(d, results[i], n);
		ok = ok && values[0] == 2.0f * (float)i && values[n - 1] == 2.0f * (float)i + (float)(n - 1);
	}
	expect(ok, "lifetimes: values");

	/* release the device with work queued */
	const Buffer a = upload(d, std::vector<float>(n, 1.0f));
	const Buffer out = d.create_buffer(n * 4, MemFlag::READ_WRITE);
	expect(d.set_args(k, a, out, 2.0f) && d.run_kernel(k, 1, &n, nullptr, nullptr, stream),
		"lifetimes: last dispatch");
	d.release_buffer(a);
}

/* Threadgroup counts read from a buffer. CUDA launches the maximum. */
static void test_indirect(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::dispatch, "scale_add");
	const size_t n = 256, local = 16;
	const uint32_t groups[4] = { 9, 3, 1, 1 };
	const Buffer a = upload(d, std::vector<float>(n, 1.0f)), out = upload(d, std::vector<float>(n, 0.0f));
	const Buffer counts = d.write_buffer(groups, sizeof(groups), MemFlag::READ_WRITE);
	expect(d.set_args(k, a, out, 2.0f) && d.run_kernel_indirect(k, 1, counts, 4, &n, &local), "indirect: runs");
	d.finish();
	std::vector<float> result(n);
	d.read_buffer(out, result.data(), n * 4);
	const size_t run = d.info().api == husk::Api::CUDA ? n : groups[1] * local;
	bool right = true;
	for (size_t i = 0; i < n; ++i)
		right = right && result[i] == (i < run ? 2.0f + (float)i : 0.0f);
	expect(right, "indirect: the counted groups and no others");
	d.release_buffer(a);
	d.release_buffer(out);
	d.release_buffer(counts);
}

/* Buffers that share host memory. */
static void test_sharing(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::dispatch, "scale_add");
	const size_t align = d.info().share_alignment;
	if (align == 0)
		return;
	const size_t bytes = std::max<size_t>(align, 4096), n = bytes / 4;
	std::vector<char> room(2 * bytes + align);
	char* memory = room.data() + (align - (uintptr_t)room.data() % align) % align;
	float* values = (float*)memory;
	std::fill(values, values + n, 1.0f);

	const Buffer shared = d.share_buffer(memory, bytes, MemFlag::READ_WRITE);
	expect((bool)shared && d.host_pointer(shared) == memory, "sharing: in place");
	expect(d.total_allocated() == 0, "sharing: takes no memory");
	const Buffer own = d.create_buffer(bytes, MemFlag::READ_WRITE);
	expect(d.set_args(k, shared, own, 2.0f) && d.run_kernel(k, 1, &n, nullptr), "sharing: read");
	expect(d.set_args(k, own, shared, 1.0f) && d.run_kernel(k, 1, &n, nullptr), "sharing: write");
	d.release_buffer(shared);   /* waits for the device */
	expect(values[0] == 2.0f && values[n - 1] == 2.0f + 2.0f * (float)(n - 1), "sharing: values");
	const float* mine = (const float*)d.host_pointer(own);
	expect(mine && mine[5] == 7.0f, "sharing: the device's buffer from the host");
	d.release_buffer(own);

	g_errors.clear();
	expect_error((bool)d.share_buffer(memory + 1, bytes, MemFlag::READ_WRITE), "are not multiples of");
	expect_error(d.host_pointer(shared) != nullptr, "invalid buffer handle");
}

/* Simulates a fault with work pending on two streams. */
static void test_fault(Device& d)
{
	const Kernel k = d.get_kernel(husk_programs::dispatch, "scale_add");
	const size_t n = 64;
	const Buffer a = upload(d, std::vector<float>(n, 1.0f));
	const Buffer out = d.create_buffer(n * 4, MemFlag::READ_WRITE);
	const husk::Stream stream = d.create_stream();
	expect(d.set_args(k, a, out, 2.0f) && d.run_kernel(k, 1, &n, nullptr) &&
		d.run_kernel(k, 1, &n, nullptr, nullptr, stream), "fault: before");
	d.finish();
	expect(!d.failed(), "fault: none yet");
	expect(d.run_kernel(k, 1, &n, nullptr, nullptr, stream), "fault: work left open");

	husk::device_backend(d)->fault()->raise("injected by the test");
	expect(d.failed(), "fault: known");
	g_errors.clear();
	expect_error(d.run_kernel(k, 1, &n, nullptr), "run_kernel refused: the device failed earlier (injected");
	expect_error((bool)d.create_buffer(64, MemFlag::READ_WRITE), "create_buffer refused");
	expect_error(d.update_buffer(a, &n, 4, 0), "update_buffer refused");
	d.finish();                /* returns immediately */
	d.release_buffer(a);
}

int main(int argc, char** argv)
{
	const std::string kind = argc > 1 ? argv[1] : "cpu";
	husk::set_log_callback(log);
	husk::Runtime runtime;
	const husk::DeviceInfo* tested = nullptr;
	std::unique_ptr<Device> reference;
	for (int i = 0; i < runtime.device_count(); ++i) {
		const husk::DeviceInfo& info = runtime.device(i);
		const bool cpu = info.api == husk::Api::NATIVE;
		const bool wanted = kind == "cpu" ? cpu : kind == "ispc" ? info.api == husk::Api::ISPC
			: info.api == husk::Api::METAL || info.api == husk::Api::CUDA;
		if (cpu)
			reference.reset(runtime.create_device(info));
		if (!tested && wanted)
			tested = &info;
	}
	if (!reference || !tested) {
		fprintf(stderr, "FAIL: no device\n");
		return 1;
	}
	printf("testing %s\n", tested->name);

	const struct {
		const char* name;
		std::function<void(Device&)> run;
	} tests[] = {
		{ "trivial", test_trivial },
		{ "lifetimes", test_lifetimes },
		{ "checks", test_checks },
		{ "streams", test_streams },
		{ "indirect", test_indirect },
		{ "sharing", test_sharing },
		{ "fault", test_fault },
		{ "ids", test_ids },
		{ "arguments", test_arguments },
		{ "groups", test_groups },
		{ "barriers", test_barriers },
		{ "atomics", test_atomics },
		{ "maths", [&](Device& d) { test_maths(d, husk_programs::maths, *reference,
			kind == "ispc" ? 2e-5f : 4e-6f); } },
		{ "fast_maths", [&](Device& d) { test_maths(d, husk_programs::fast_maths, *reference, 1e-3f); } },
#ifdef HUSK_EXT_RT
		{ "rays_refused", test_rays_refused },
		{ "rays", test_rays },
#endif
	};
	for (const auto& test : tests) {
		const bool wanted = argc < 3 || std::any_of(argv + 2, argv + argc,
			[&](const char* name) { return strcmp(name, test.name) == 0; });
		if (!wanted)
			continue;
		g_errors.clear();
		std::unique_ptr<Device> device(runtime.create_device(*tested));
		if (device)
			test.run(*device);
		expect((bool)device, "a device");
		device.reset();   /* including anything the test did not release */
		if (!g_errors.empty()) {
			fprintf(stderr, "FAIL: %s logged\n%s", test.name, g_errors.c_str());
			g_failures++;
		}
	}
	if (g_failures)
		return 1;
	printf("ok\n");
	return 0;
}
