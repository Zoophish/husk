/* Ray queries, compared with a host test of every triangle. */

#include "harness.h"
#include "husk/husk_rt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>

namespace rt = husk::rt;

namespace {

struct Ray {
	Float3 origin;
	Float3 direction;
};

/* matches Result in rays.h */
struct Result {
	float t;
	float pad;
	float barycentrics[2];
	uint32_t instance, geometry, primitive;
	uint32_t pad2;
	uint32_t found;
	uint32_t asked;
};

constexpr int GRID = 24;
constexpr unsigned TRIANGLES = 2 * GRID * GRID;
constexpr float FAR = 1000.0f;

/* An indexed grid of triangles with varying height. */
void make_ground(std::vector<float>& positions, std::vector<uint32_t>& indices)
{
	for (int y = 0; y <= GRID; ++y)
		for (int x = 0; x <= GRID; ++x) {
			const float u = (float)x - GRID / 2, v = (float)y - GRID / 2;
			positions.insert(positions.end(),
				{ u, v, std::sin(u * 0.9f) * std::cos(v * 0.7f) });
		}
	for (uint32_t y = 0; y < GRID; ++y)
		for (uint32_t x = 0; x < GRID; ++x) {
			const uint32_t a = y * (GRID + 1) + x, b = a + 1, c = a + GRID + 1, d = c + 1;
			indices.insert(indices.end(), { a, b, c, b, d, c });
		}
}

struct Scene {
	rt::Accel top;
	Buffer handle;
};

/* Four instances:
     user id 7,  mask 1: the ground
     user id 8,  mask 2: the ground, not opaque, raised by 20
     user id 9,  mask 4: a box around a ball at x = 0
     user id 10, mask 4: a box around a ball at x = 30, scaled by 2
   Releases the source buffers and bottom-level structures immediately. */
Scene make_scene(Device& d, unsigned flags)
{
	std::vector<float> positions;
	std::vector<uint32_t> indices;
	make_ground(positions, indices);
	const Buffer vertices = upload(d, positions), triangles = upload(d, indices);
	const Buffer box = upload<float>(d, { -1, -1, -1, 1, 1, 1 });
	const bool boxes = d.info().api != husk::Api::NATIVE &&
		d.info().api != husk::Api::ISPC;   /* not supported by Embree */

	rt::Geometry ground;
	ground.data = vertices;
	ground.indices = triangles;
	ground.vertices = (unsigned)positions.size() / 3;
	ground.count = TRIANGLES;
	rt::Geometry ball;
	ball.kind = rt::GeometryKind::AABBS;
	ball.data = box;
	ball.count = 1;
	rt::Accel blas[2] = { rt::build_blas(d, &ground, 1, {}, flags),
		boxes ? rt::build_blas(d, &ball, 1, {}, flags) : rt::Accel{} };
	const bool compacting = flags & rt::BUILD_ALLOW_COMPACTION;
	if (compacting) {
		expect(rt::compact(d, blas, boxes ? 2 : 1), "rays: compact bottom-level structures");
		expect_error(rt::compact(d, blas, 1), "is already compact");
	}

	rt::Instance instances[4];
	instances[0].user_id = 7;
	instances[0].mask = 1;
	instances[1].user_id = 8;
	instances[1].mask = 2;
	instances[1].transform[11] = 20.0f;
	instances[1].opacity = rt::Opacity::NON_OPAQUE;
	instances[2].blas = instances[3].blas = 1;
	instances[2].user_id = 9;
	instances[3].user_id = 10;
	instances[2].mask = instances[3].mask = 4;
	instances[2].transform[11] = instances[3].transform[11] = 40.0f;
	instances[3].transform[9] = 30.0f;
	for (int i : { 0, 4, 8 })
		instances[3].transform[i] = 2.0f;

	Scene scene;
	scene.top = rt::build_tlas(d, instances, boxes ? 4 : 2, blas, boxes ? 2 : 1, {}, flags);
	expect((bool)scene.top, "rays: scene");
	if (compacting)
		expect(rt::compact(d, &scene.top, 1), "rays: compact the top-level structure");
	else
		expect_error(rt::compact(d, blas, 1), "was not built with BUILD_ALLOW_COMPACTION");
	rt::release(d, blas[0]);
	if (boxes)
		rt::release(d, blas[1]);
	d.release_buffer(vertices);
	d.release_buffer(triangles);
	d.release_buffer(box);
	scene.handle = upload<uint64_t>(d, { rt::handle(d, scene.top) });
	return scene;
}

std::vector<Result> trace(Device& d, const Scene& scene, const char* kernel,
                          const std::vector<Ray>& rays, uint32_t mask)
{
	const Kernel k = d.get_kernel(strcmp(kernel, "trace") == 0
		? husk_programs::rays : husk_programs::ray_filter, kernel);
	const size_t n = rays.size();
	const Buffer in = upload(d, rays), out = d.create_buffer(n * sizeof(Result), MemFlag::READ_WRITE);
	expect(d.set_args(k, scene.handle, in, out, mask, FAR) && d.run_kernel(k, 1, &n, nullptr),
		"rays: dispatch");
	d.release_buffer(in);
	return download<Result>(d, out, n);
}

std::vector<Ray> make_rays()
{
	std::mt19937 random(1);
	std::uniform_real_distribution<float> spread(-1.0f, 1.0f);
	std::vector<Ray> rays;
	for (int i = 0; i < 2000; ++i)
		rays.push_back({ { 14 * spread(random), 14 * spread(random), 5.0f + spread(random) },
			{ spread(random), spread(random), i % 4 ? -1.0f : 1.0f } });
	/* rays that hit vertices and shared edges */
	for (int i = -8; i < 8; ++i)
		rays.push_back({ { (float)i, 0.5f * (float)i, 6.0f }, { 0, 0, -1 } });
	return rays;
}

/* Tests every triangle of the ground at height z and returns the nearest hit. */
Result nearest_of_all(const Ray& ray, float z)
{
	static std::vector<float> p;
	static std::vector<uint32_t> index;
	if (p.empty())
		make_ground(p, index);
	const double o[3] = { ray.origin.x, ray.origin.y, ray.origin.z - z };
	const double d[3] = { ray.direction.x, ray.direction.y, ray.direction.z };
	Result best = {};
	best.t = FAR;
	for (uint32_t i = 0; i < TRIANGLES; ++i) {
		/* solve o + t d = a + u (b - a) + v (c - a) by Cramer's rule */
		const float* a = &p[3 * index[3 * i]];
		const float* b = &p[3 * index[3 * i + 1]];
		const float* c = &p[3 * index[3 * i + 2]];
		double m[3][4];
		for (int k = 0; k < 3; ++k) {
			m[k][0] = -d[k];
			m[k][1] = (double)b[k] - a[k];
			m[k][2] = (double)c[k] - a[k];
			m[k][3] = o[k] - a[k];
		}
		const auto det = [&](int x, int y, int w) {
			return m[0][x] * (m[1][y] * m[2][w] - m[1][w] * m[2][y])
			     - m[0][y] * (m[1][x] * m[2][w] - m[1][w] * m[2][x])
			     + m[0][w] * (m[1][x] * m[2][y] - m[1][y] * m[2][x]);
		};
		const double whole = det(0, 1, 2);
		if (whole == 0.0)
			continue;
		const double t = det(3, 1, 2) / whole, u = det(0, 3, 2) / whole, v = det(0, 1, 3) / whole;
		if (u < 0 || v < 0 || u + v > 1 || t <= 0 || t >= best.t)
			continue;
		best = { (float)t, 0, { (float)u, (float)v }, 0, 0, i, 0, 1, 0 };
	}
	return best;
}

/* A ray that hits an edge may report either triangle, so barycentrics
   are only compared if both results report the same one. */
int disagreements(const std::vector<Result>& a, const std::vector<Result>& b)
{
	int count = 0;
	for (size_t i = 0; i < a.size(); ++i) {
		const Result &x = a[i], &y = b[i];
		bool same = x.found == y.found;
		if (same && (x.found & 1)) {
			same = std::fabs(x.t - y.t) <= 1e-4f * std::max(1.0f, y.t) && x.instance == y.instance;
			if (x.primitive == y.primitive)
				same = same && std::fabs(x.barycentrics[0] - y.barycentrics[0]) < 1e-3f &&
					std::fabs(x.barycentrics[1] - y.barycentrics[1]) < 1e-3f;
		}
		count += !same;
	}
	return count;
}

void test_against_all(Device& d, const Scene& scene, const std::vector<Ray>& rays)
{
	const auto ground = trace(d, scene, "trace", rays, 1), lifted = trace(d, scene, "trace", rays, 2);
	const auto both = trace(d, scene, "trace", rays, 3);
	std::vector<Result> known, known_lifted, known_both;
	for (const Ray& ray : rays) {
		for (float z : { 0.0f, 20.0f }) {
			Result r = nearest_of_all(ray, z);
			r.instance = z == 0.0f ? 7 : 8;
			r.found = r.found ? 3 : 0;
			(z == 0.0f ? known : known_lifted).push_back(r);
		}
		const Result &a = known.back(), &b = known_lifted.back();
		known_both.push_back(b.found && (!a.found || b.t < a.t) ? b : a);
	}
	const Kernel any = d.get_kernel(husk_programs::rays, "trace_any");
	const size_t n = rays.size();
	const Buffer in = upload(d, rays), out = d.create_buffer(n * 4, MemFlag::READ_WRITE);
	expect(d.set_args(any, out, FAR, in, 1u, scene.handle) && d.run_kernel(any, 1, &n, nullptr),
		"rays: dispatch of a second kernel");
	d.release_buffer(in);
	const auto hits = download<uint32_t>(d, out, n);
	bool same = true;
	for (size_t i = 0; i < n; ++i)
		same = same && hits[i] == (known[i].found & 2);
	expect(same, "rays: a second kernel in the program");

	const std::vector<Ray> at_box = { { { 0.0f, 0.0f, 50.0f }, { 0, 0, -1 } } };
	expect(!trace(d, scene, "trace", at_box, 4)[0].found, "rays: boxes ignored");
	expect(disagreements(ground, known) == 0, "rays: nearest of all triangles");
	expect(disagreements(both, known_both) == 0, "rays: nearest of two instances");
	expect(disagreements(lifted, known_lifted) == 0, "rays: through a transform");
}

/* Checks the filter in ray_filter.husk on triangles and boxes. */
void test_filter(Device& d, const Scene& scene, const std::vector<Ray>& rays)
{
	const auto open = trace(d, scene, "trace", rays, 2);
	const auto cut = trace(d, scene, "trace_filtered", rays, 2);
	bool even = true, asked = true, kept = true;
	int cut_away = 0;
	for (size_t i = 0; i < rays.size(); ++i) {
		even = even && (!(cut[i].found & 1) || cut[i].primitive % 2 == 0);
		asked = asked && (!open[i].found || cut[i].asked);
		if (open[i].found && open[i].primitive % 2 == 0)
			kept = kept && (cut[i].found & 1) && std::fabs(cut[i].t - open[i].t) < 1e-3f;
		cut_away += (open[i].found & 1) && !(cut[i].found & 1);
	}
	expect(even && cut_away > 0, "rays: the filter's triangles are gone");
	expect(asked, "rays: the filter is asked");
	expect(kept, "rays: the others stay");
	const auto opaque = trace(d, scene, "trace_filtered", rays, 1);
	expect(std::none_of(opaque.begin(), opaque.end(), [](const Result& r) { return r.asked; }),
		"rays: opaque triangles pass the filter by");

	const std::vector<Ray> at_balls = {
		{ { 0.0f, 0.0f, 50.0f }, { 0, 0, -1 } },     /* top of the small ball */
		{ { 30.0f, 0.0f, 50.0f }, { 0, 0, -2 } },    /* top of the large ball; the direction has length 2 */
		{ { 0.9f, 0.9f, 50.0f }, { 0, 0, -1 } },     /* corner of the box, missing the ball */
		{ { 0.0f, 0.0f, 50.0f }, { 0, 0, 1 } } };    /* away from both */
	const auto balls = trace(d, scene, "trace_filtered", at_balls, 4);
	expect(balls[0].found == 3 && std::fabs(balls[0].t - 9.0f) < 1e-3f && balls[0].instance == 9 &&
		balls[0].barycentrics[0] == 0.25f && balls[0].barycentrics[1] == 0.75f, "rays: a ball");
	expect(balls[1].found == 3 && std::fabs(balls[1].t - 4.0f) < 1e-3f && balls[1].instance == 10,
		"rays: a ball in a scaled instance");
	expect(balls[2].found == 0 && balls[2].asked == 1, "rays: past a ball");
	expect(balls[3].found == 0, "rays: away from the balls");
	const auto unfiltered = trace(d, scene, "trace", at_balls, 4);
	expect(std::none_of(unfiltered.begin(), unfiltered.end(),
		[](const Result& r) { return r.found; }), "rays: no boxes without a filter");
}

} /* anonymous namespace */

/* Shader validation breaks acceleration structures on Metal, so ray
   tracing must be unavailable. */
void test_rays_refused(Device& d)
{
	const char* value = getenv("MTL_SHADER_VALIDATION");
	if (d.info().api != husk::Api::METAL || !value || value[0] == '0')
		return;
	g_errors.clear();
	expect_error(rt::available(d), "shader validation breaks acceleration structures");
	const rt::Geometry nothing;
	expect_error((bool)rt::build_blas(d, &nothing, 1), "no ray tracing on this device");
}

void test_rays(Device& d)
{
	/* a CPU backend built without Embree, or Metal 3 */
	const bool optional = d.info().type == husk::DeviceType::CPU || !strcmp(d.info().version, "Metal 3");
	if (optional && !rt::available(d)) {
		const rt::Geometry nothing;
		expect_error((bool)rt::build_blas(d, &nothing, 1), "no ray tracing on this device");
		return;
	}
	if (!rt::available(d)) {
		expect(false, "rays: ray tracing on this device");
		return;
	}
	const std::vector<Ray> rays = make_rays();
	for (unsigned flags : { rt::BUILD_DEFAULT + 0u, rt::BUILD_FAST_TRACE + 0u, rt::BUILD_FAST_BUILD + 0u,
	                        rt::BUILD_LOW_MEMORY | rt::BUILD_ALLOW_COMPACTION }) {
		const Scene scene = make_scene(d, flags);
		test_against_all(d, scene, rays);
		if (d.info().api == husk::Api::METAL)
			test_filter(d, scene, rays);
		d.release_buffer(scene.handle);
		rt::release(d, scene.top);
		expect_error(rt::handle(d, scene.top) != 0, "invalid acceleration structure handle");
	}
}
