/**
 * Tests for drawing a tile in two steps, first which triangle can be seen where and then the colors: the parts it takes, and whole
 * pictures, which have to be the same to the bit as when every triangle gets drawn on its own, one after the other. the same for
 * shadow maps, which have no colors but get drawn from near to far too.
 */

#include "../src/render/renderer_detail.hpp"
#include "../src/render/visible_first.hpp"
#include "../src/render/camera.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace openrast::render_detail;
using openrast::simd::MSAA_SAMPLES;
using openrast::simd::pixel_rect_t;

int32_t random_int(std::mt19937 &rng, const int32_t first, const int32_t last) {
    return std::uniform_int_distribution<int32_t>(first, last)(rng);
}

pixel_rect_t random_rect(std::mt19937 &rng, const pixel_rect_t &in) {
    const int32_t x0 = random_int(rng, in.min_x, in.max_x), x1 = random_int(rng, in.min_x, in.max_x);
    const int32_t y0 = random_int(rng, in.min_y, in.max_y), y1 = random_int(rng, in.min_y, in.max_y);
    return {std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)};
}

/**
 * @brief a tile somewhere on a screen, of any size: those at its right and at its bottom are cut off
 */
pixel_rect_t random_tile(std::mt19937 &rng, const int32_t width, const int32_t height) {
    const int32_t w = random_int(rng, 1, LARGEST_TILE), h = random_int(rng, 1, LARGEST_TILE);
    const int32_t x = random_int(rng, 0, width - w), y = random_int(rng, 0, height - h);
    return {x, y, x + w - 1, y + h - 1};
}

// ---- the parts ----

/**
 * @brief the smallest policy that wants to know how much of a tile its triangles cover
 */
struct depth_only_policy_t {
    static constexpr int N = 0;
    static constexpr float NEAR_TO_FAR = 1.0f;
};

/**
 * @brief a triangle gets into the list of every tile it covers a sample of, once. when the box around it is several tiles wide and
 *        high, it doesn't get into those that lie on the outer side of one of its edges
 */
void test_tiles() {
    std::mt19937 rng(19);
    int missing = 0, needless = 0, more_than_once = 0, listed = 0, in_boxes = 0;
    int full = 0, wrong_full = 0, single = 0, wrong_single = 0, wrong = 0;
    double pixels_covered = 0.0, pixels_expected = 0.0;
    for (int round = 0; round < 400; ++round) {
        const bool msaa = round % 2 == 1;
        const pixel_rect_t screen = {0, 0, random_int(rng, 40, 260), random_int(rng, 40, 200)};
        const tile_grid_t grid = tile_grid_t::make(screen, 2);
        frame_t frame{};
        frame.sample_reach = msaa ? openrast::simd::MSAA_REACH : 0.0f;

        // from a few pixels to several times the screen
        const float size = std::exp2(static_cast<float>(random_int(rng, 2, 10)));
        std::uniform_real_distribution<float> around(-size, size);
        const float middle_x = static_cast<float>(random_int(rng, 0, screen.max_x)), middle_y = static_cast<float>(random_int(rng, 0, screen.max_y));
        vec4f_t corners[3];
        float x[3], y[3];
        for (int k = 0; k < 3; ++k) {
            x[k] = openrast::simd::snap_to_subpixel(middle_x + around(rng));
            y[k] = openrast::simd::snap_to_subpixel(middle_y + around(rng));
            corners[k] = {x[k], y[k], 0.0f, 1.0f};
        }
        bin_chunk_t chunk;
        chunk.reset(grid.count());
        const uint32_t indexes[3] = {0, 1, 2};
        bin_sink_t<depth_only_policy_t>{frame, grid, chunk, corners}.mesh_triangle(0, indexes);

        const exact_triangle_t exact(x, y);
        pixel_rect_t box = {1, 1, 0, 0};
        openrast::simd::triangle_pixel_bounds(x[0], y[0], x[1], y[1], x[2], y[2], screen, &box, frame.sample_reach);
        const bool corners_of_box = box.min_x >> grid.shift != box.max_x >> grid.shift && box.min_y >> grid.shift != box.max_y >> grid.shift;
        for (size_t tile = 0; tile < grid.count(); ++tile) {
            const pixel_rect_t rect = grid.tile_rect(tile);
            int covered = 0;
            bool outer[3] = {true, true, true}; // of which edge all samples of the tile are on the outer side
            for (int32_t py = rect.min_y; py <= rect.max_y; ++py) {
                for (int32_t px = rect.min_x; px <= rect.max_x; ++px) {
                    for (int s = 0; s < (msaa ? MSAA_SAMPLES : 1); ++s) {
                        const int64_t at_x = px * 16 + 8 + (msaa ? std::lround(openrast::simd::MSAA_SAMPLE_X[s] * 16.0f) : 0);
                        const int64_t at_y = py * 16 + 8 + (msaa ? std::lround(openrast::simd::MSAA_SAMPLE_Y[s] * 16.0f) : 0);
                        covered += exact.inside(at_x, at_y);
                        for (int k = 0; k < 3; ++k) outer[k] = outer[k] && !exact.inside_of(k, at_x, at_y);
                    }
                }
            }
            const size_t entries = chunk.tiles[tile].entries.size();
            missing += covered > 0 && entries == 0;
            more_than_once += entries > 1;
            // with msaa the box around the samples of a tile is a bit larger than they are, so an edge may just touch it
            needless += entries > 0 && !msaa && corners_of_box && (outer[0] || outer[1] || outer[2]);
            listed += entries > 0;
            if (!msaa && entries > 0) {
                const float area = chunk.tiles[tile].area, pixels = static_cast<float>((rect.max_x - rect.min_x + 1) * (rect.max_y - rect.min_y + 1));
                const bool all = static_cast<float>(covered) == pixels && corners_of_box;
                full += all;
                wrong_full += all && area != pixels;
                // one that lies in a single tile, not a part of it
                const bool alone = rect.min_x * 16 <= std::min({exact.x[0], exact.x[1], exact.x[2]}) && rect.max_x * 16 + 16 >= std::max({exact.x[0], exact.x[1], exact.x[2]}) &&
                                   rect.min_y * 16 <= std::min({exact.y[0], exact.y[1], exact.y[2]}) && rect.max_y * 16 + 16 >= std::max({exact.y[0], exact.y[1], exact.y[2]});
                const int64_t twice = (exact.x[1] - exact.x[0]) * (exact.y[2] - exact.y[0]) - (exact.y[1] - exact.y[0]) * (exact.x[2] - exact.x[0]);
                single += alone;
                wrong_single += alone && area != static_cast<float>(twice) / 512.0f;
                wrong += !(area > 0.0f && area <= pixels);
                pixels_covered += covered;
                pixels_expected += area;
            }
            in_boxes += box.min_x <= box.max_x && rect.max_x >= box.min_x && rect.min_x <= box.max_x && rect.max_y >= box.min_y && rect.min_y <= box.max_y;
        }
    }
    CHECK(missing == 0 && more_than_once == 0, "tiles: %d with a triangle that isn't in their list, %d that have one twice", missing, more_than_once);
    CHECK(needless == 0, "tiles: %d have a triangle that lies on the other side of an edge", needless);
    CHECK(listed > 1000 && listed < in_boxes * 3 / 4, "tiles: %d lists for %d tiles in boxes around triangles", listed, in_boxes);
    CHECK(full > 100 && wrong_full == 0, "tiles: %d of %d that are covered completely count as something else", wrong_full, full);
    CHECK(single > 20 && wrong_single == 0, "tiles: %d of %d triangles in a single tile have another area", wrong_single, single);
    CHECK(wrong == 0 && std::fabs(pixels_expected / pixels_covered - 1.0) < 0.2, "tiles: %.0f pixels covered and %.0f expected, %d areas can't be",
          pixels_covered, pixels_expected, wrong);

    // half of a square: of the tiles along its diagonal it covers half as well
    const tile_grid_t grid = tile_grid_t::make({0, 0, 255, 255}, 2);
    const frame_t frame{};
    bin_chunk_t chunk;
    chunk.reset(grid.count());
    const vec4f_t corners[3] = {{0.0f, 0.0f, 0.0f, 1.0f}, {256.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 256.0f, 0.0f, 1.0f}};
    const uint32_t indexes[3] = {0, 1, 2};
    bin_sink_t<depth_only_policy_t>{frame, grid, chunk, corners}.mesh_triangle(0, indexes);
    float area = 0.0f;
    for (const tile_list_t &list : chunk.tiles) area += list.area;
    CHECK(area == 32768.0f, "tiles: half of a square covers %g pixels", static_cast<double>(area));
}

/**
 * @brief the rectangle around everything that was marked
 */
void test_marks() {
    std::mt19937 rng(1);
    int wrong = 0, nothing = 0;
    for (int round = 0; round < 3000; ++round) {
        seen_marks_t marks;
        int min_x = LARGEST_TILE, min_y = LARGEST_TILE, max_x = -1, max_y = -1;
        for (int i = random_int(rng, 0, 4); i > 0; --i) {
            const int x = random_int(rng, 0, LARGEST_TILE - 1), y = random_int(rng, 0, LARGEST_TILE - 1);
            // none beyond the tile, but at least one
            const uint32_t inside = (1u << std::min(8, LARGEST_TILE - x)) - 1;
            const uint32_t pixels = (static_cast<uint32_t>(random_int(rng, 0, 255)) | 1u << random_int(rng, 0, 7)) & inside;
            if (pixels == 0) continue;
            marks.add(x, y, pixels);
            for (int k = 0; k < 8; ++k) {
                if (!(pixels >> k & 1)) continue;
                min_x = std::min(min_x, x + k);
                max_x = std::max(max_x, x + k);
            }
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
        }
        const seen_pixels_t seen = marks.pixels();
        if (max_x < 0) {
            ++nothing;
            wrong += seen.min_x <= seen.max_x;
        } else {
            wrong += seen.min_x != min_x || seen.min_y != min_y || seen.max_x != max_x || seen.max_y != max_y;
        }
    }
    CHECK(wrong == 0 && nothing > 100, "visible first: %d of 3000 rectangles wrong, %d of them empty", wrong, nothing);
}

/**
 * @brief every pixel and sample of a tile keeps what was written to it last, and beyond the tile there is nobody
 */
void test_owners() {
    std::mt19937 rng(2);
    tile_owners_t owners;
    int wrong = 0, not_empty = 0;
    // one object for tiles of all sizes, with more samples than before and with fewer
    for (int round = 0; round < 300; ++round) {
        const int samples = round % 3 == 0 ? 1 : MSAA_SAMPLES;
        const pixel_rect_t tile = random_tile(rng, 5000, 3000);
        const int32_t width = tile.max_x - tile.min_x + 1, height = tile.max_y - tile.min_y + 1;
        const size_t row = static_cast<size_t>(width), plane = row * static_cast<size_t>(height);
        std::vector<int32_t> expected(static_cast<size_t>(samples) * plane, tile_owners_t::NOBODY);
        const auto at = [&](const int s, const int32_t x, const int32_t y) { return static_cast<size_t>(s) * plane + static_cast<size_t>(y) * row + static_cast<size_t>(x); };
        const auto differences = [&] {
            int sum = 0;
            for (int s = 0; s < samples; ++s) {
                for (int32_t y = 0; y < height; ++y) {
                    for (int32_t x = 0; x < width; ++x) {
                        alignas(32) int32_t got[8];
                        _mm256_store_si256(reinterpret_cast<__m256i *>(got), owners.load(tile.min_x + x, tile.min_y + y, s));
                        for (int32_t k = 0; k < 8; ++k) sum += got[k] != (x + k < width ? expected[at(s, x + k, y)] : tile_owners_t::NOBODY);
                    }
                }
            }
            return sum;
        };

        owners.reset(tile, samples);
        not_empty += differences();
        for (int step = 0; step < 200; ++step) {
            const int32_t x = random_int(rng, 0, width - 1), y = random_int(rng, 0, height - 1);
            const int s = random_int(rng, 0, samples - 1), number = random_int(rng, 0, 100000);
            alignas(32) int32_t mask[8];
            for (int32_t k = 0; k < 8; ++k) {
                mask[k] = x + k < width && random_int(rng, 0, 1) ? -1 : 0;
                if (mask[k]) expected[at(s, x + k, y)] = number;
            }
            owners.store(tile.min_x + x, tile.min_y + y, s, _mm256_load_si256(reinterpret_cast<const __m256i *>(mask)), _mm256_set1_epi32(number));
        }
        wrong += differences();
    }
    CHECK(not_empty == 0, "visible first: %d pixels belong to somebody in a new tile", not_empty);
    CHECK(wrong == 0, "visible first: %d pixels belong to somebody else", wrong);
}

/**
 * @brief every triangle comes once, one range of depths after the other, inside of a range in the order they came in, and the
 *        nearest depth of all that are left is known
 */
void test_order() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> depth(-1.0f, 1.0f);
    int lost = 0, back = 0, mixed = 0, wrong_nearest = 0;
    size_t most_ranges = 0;
    for (int round = 0; round < 500; ++round) {
        const uint32_t count = static_cast<uint32_t>(random_int(rng, 1, 300));
        std::vector<tile_triangle_t> triangles(count);
        float low = INFINITY, high = -INFINITY;
        const float same = depth(rng);
        for (uint32_t i = 0; i < count; ++i) {
            // depths all over the place, all the same, only a few of them, and most of them close together
            const float at[4] = {depth(rng), same, std::round(depth(rng) * 2.0f) * 0.5f, i % 50 == 7 ? depth(rng) : same + 1e-5f * depth(rng)};
            triangles[i] = {at[round % 4], i, 0, 0};
            low = std::min(low, triangles[i].nearest);
            high = std::max(high, triangles[i].nearest);
        }

        depth_order_t order(triangles.data(), count, low, high);
        std::vector<int> times(count);
        size_t ranges = 0;
        float nearest = NAN, farthest_before = -INFINITY;
        for (uint32_t n = order.next_range(&nearest); n != depth_order_t::NONE; n = order.next_range(&nearest)) {
            ++ranges;
            float least = INFINITY, farthest = -INFINITY;
            for (uint32_t i = 0; i < count; ++i) {
                if (times[i] == 0) least = std::min(least, triangles[i].nearest);
            }
            wrong_nearest += nearest != least;
            for (uint32_t before = 0; n != depth_order_t::NONE; before = n, n = triangles[n].next) {
                ++times[n];
                back += n < before;
                mixed += triangles[n].nearest < farthest_before;
                farthest = std::max(farthest, triangles[n].nearest);
            }
            farthest_before = farthest;
        }
        for (const int t : times) lost += t != 1;
        most_ranges = std::max(most_ranges, ranges);
    }
    CHECK(lost == 0, "visible first: %d triangles don't come exactly once", lost);
    CHECK(back == 0 && mixed == 0, "visible first: %d triangles are in front of earlier ones of their range, %d are nearer than the range before", back, mixed);
    CHECK(wrong_nearest == 0 && most_ranges > 40, "visible first: the nearest depth is wrong %d times, %zu ranges", wrong_nearest, most_ranges);

    // numbers a broken model can have don't lose any
    std::vector<tile_triangle_t> broken;
    for (const float z : {NAN, 0.5f, INFINITY, -INFINITY, NAN, 0.25f}) broken.push_back({z, 0, 0, 0});
    for (const float low : {-INFINITY, 0.25f}) {
        depth_order_t order(broken.data(), static_cast<uint32_t>(broken.size()), low, INFINITY);
        size_t come = 0;
        float nearest;
        for (uint32_t n = order.next_range(&nearest); n != depth_order_t::NONE; n = order.next_range(&nearest)) {
            for (; n != depth_order_t::NONE; n = broken[n].next) ++come;
        }
        CHECK(come == broken.size(), "visible first: %zu of %zu triangles with broken depths come", come, broken.size());
    }
}

/**
 * @brief what lies behind the farthest pixel of every block it touches is hidden, and nothing else. what is around the tile
 *        belongs to other threads and doesn't matter
 */
void test_farthest() {
    constexpr int32_t W = 200, H = 150;
    constexpr size_t PLANE = static_cast<size_t>(W) * H;
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> any(-1.0f, 1.0f);
    int wrongly_hidden = 0, missed = 0, hidden = 0, wrong_farthest = 0;
    for (int round = 0; round < 400; ++round) {
        const int samples = round % 2 ? MSAA_SAMPLES : 1;
        const bool cleared = round % 4 < 2;
        const pixel_rect_t tile = random_tile(rng, W, H);
        std::vector<float> planes(static_cast<size_t>(samples) * PLANE);
        for (float &z : planes) z = any(rng) * 100.0f;
        const auto at = [&](const int s, const int32_t x, const int32_t y) -> float & { return planes[static_cast<size_t>(s) * PLANE + static_cast<size_t>(y * W + x)]; };
        const float before = 0.5f * any(rng); // about how far away what is there already is
        for (int s = 0; s < samples; ++s) {
            for (int32_t y = tile.min_y; y <= tile.max_y; ++y) {
                for (int32_t x = tile.min_x; x <= tile.max_x; ++x) at(s, x, y) = cleared ? INFINITY : before + 0.1f * any(rng);
            }
        }
        // a block that reaches out of the tile at the right may count as if there were pixels with depth 0
        const auto farthest_of = [&](const pixel_rect_t &asked) {
            const auto first = [](const int32_t p, const int32_t start) { return start + (p - start) / 8 * 8; };
            const int32_t x0 = first(asked.min_x, tile.min_x), x1 = first(asked.max_x, tile.min_x) + 7;
            const int32_t y0 = first(asked.min_y, tile.min_y), y1 = first(asked.max_y, tile.min_y) + 7;
            float farthest = x1 > tile.max_x ? 0.0f : -INFINITY;
            for (int s = 0; s < samples; ++s) {
                for (int32_t y = y0; y <= std::min(y1, tile.max_y); ++y) {
                    for (int32_t x = x0; x <= std::min(x1, tile.max_x); ++x) farthest = std::max(farthest, at(s, x, y));
                }
            }
            return farthest;
        };

        tile_depth_t depth({nullptr, planes.data(), W, PLANE}, samples, tile, cleared);
        for (int step = 0; step < 120; ++step) {
            // after a while something gets drawn, most of it big enough to cover whole blocks. pixels only get nearer
            if (step % 3 == 0 && step > 10) {
                const pixel_rect_t drawn = step % 9 == 0 ? tile : random_rect(rng, tile);
                const float z = any(rng) + 0.4f;
                for (int s = 0; s < samples; ++s) {
                    for (int32_t y = drawn.min_y; y <= drawn.max_y; ++y) {
                        for (int32_t x = drawn.min_x; x <= drawn.max_x; ++x) at(s, x, y) = std::min(at(s, x, y), z);
                    }
                }
                depth.change({static_cast<uint8_t>(drawn.min_x - tile.min_x), static_cast<uint8_t>(drawn.min_y - tile.min_y),
                              static_cast<uint8_t>(drawn.max_x - tile.min_x), static_cast<uint8_t>(drawn.max_y - tile.min_y)});
            }
            const pixel_rect_t asked = random_rect(rng, tile);
            const float farthest = farthest_of(asked);
            // also exactly as far away, which is not behind it
            const float nearest = step % 5 == 0 && std::isfinite(farthest) ? farthest : any(rng);
            const bool hides = depth.hides(asked, nearest);
            hidden += hides;
            wrongly_hidden += hides && !(nearest > farthest);
            missed += !hides && nearest > farthest;
            if (step % 7 == 0) wrong_farthest += depth.farthest() != farthest_of(tile);
        }
    }
    CHECK(wrongly_hidden == 0 && missed == 0 && hidden > 5000, "visible first: %d of %d hidden places can be seen, %d are missed", wrongly_hidden, hidden, missed);
    CHECK(wrong_farthest == 0, "visible first: the farthest pixel of a tile is wrong %d times", wrong_farthest);
}

// ---- one thread: into tiles first, or drawn right away ----

/**
 * @brief count triangles anywhere, every one with vertices of its own
 * @param smallest, largest of their sizes, as powers of two
 */
mesh_t make_cloud(std::mt19937 &rng, const size_t count, const float smallest = -9.0f, const float largest = -1.0f) {
    std::uniform_real_distribution<float> place(-1.0f, 1.0f), size(smallest, largest);
    mesh_t mesh;
    for (size_t t = 0; t < count; ++t) {
        const vec3f_t middle = {place(rng), place(rng), place(rng)};
        const float s = std::exp2(size(rng));
        for (int k = 0; k < 3; ++k) {
            mesh.indexes.push_back(static_cast<uint32_t>(mesh.positions.size()));
            mesh.positions.push_back({middle.x + s * place(rng), middle.y + s * place(rng), middle.z + s * place(rng)});
        }
    }
    return mesh;
}

double area_of(const mesh_t &mesh, const size_t t) {
    const vec3f_t &a = mesh.positions[mesh.indexes[3 * t]], &b = mesh.positions[mesh.indexes[3 * t + 1]], &c = mesh.positions[mesh.indexes[3 * t + 2]];
    const double ux = double{b.x} - a.x, uy = double{b.y} - a.y, uz = double{b.z} - a.z, vx = double{c.x} - a.x, vy = double{c.y} - a.y, vz = double{c.z} - a.z;
    return 0.5 * std::hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
}

/**
 * @brief the samples of a mesh together stand for as many triangles as it has, and for the same area. big ones only stand for themselves
 */
void test_samples() {
    std::mt19937 rng(31);
    for (const size_t count : {size_t{1}, size_t{7}, size_t{64}, size_t{65}, size_t{500}, size_t{8000}, size_t{100000}}) {
        mesh_t mesh = make_cloud(rng, count);
        // as large as all others together, once at the end and twice in between, and each along two other axes
        const size_t big[] = {count - 1, count / 3, count / 5};
        double total = 0.0;
        for (size_t t = 0; t < count; ++t) total += area_of(mesh, t);
        const float side = static_cast<float>(std::sqrt(2.0 * total));
        const vec3f_t axes[] = {{side, 0, 0}, {0, side, 0}, {0, 0, side}};
        for (size_t i = 0; i < 3; ++i) {
            mesh.positions[3 * big[i]] = {0, 0, 0};
            mesh.positions[3 * big[i] + 1] = axes[i];
            mesh.positions[3 * big[i] + 2] = axes[(i + 1) % 3];
        }
        total = 0.0;
        for (size_t t = 0; t < count; ++t) total += area_of(mesh, t);

        mesh_sample(&mesh);
        double triangles = 0.0, area = 0.0;
        bool in_order = true, big_ones = true;
        for (size_t i = 0; i < mesh.samples.size(); ++i) {
            const mesh_sample_t &s = mesh.samples[i];
            in_order = in_order && s.triangle < count && (i == 0 || s.triangle > mesh.samples[i - 1].triangle) && s.stands_for >= 1.0f;
            triangles += static_cast<double>(s.stands_for);
            area += static_cast<double>(s.stands_for) * area_of(mesh, s.triangle);
        }
        for (const size_t t : big) {
            const auto found = std::find_if(mesh.samples.begin(), mesh.samples.end(), [t](const mesh_sample_t &s) { return s.triangle == t; });
            big_ones = big_ones && found != mesh.samples.end() && found->stands_for == 1.0f;
        }
        const double off = count <= 64 ? 1e-6 : count < 1000 ? 0.25 : 0.1;
        CHECK(in_order && big_ones, "samples: of %zu triangles, in order %d, the big ones %d", count, in_order, big_ones);
        CHECK(std::fabs(triangles / static_cast<double>(count) - 1.0) <= off && std::fabs(area / total - 1.0) <= off,
              "samples: %zu of %zu triangles stand for %.1f, and for %.3f times the area", mesh.samples.size(), count, triangles, area / total);
        // a loop over them has to be quick
        CHECK(mesh.samples.size() <= 256 && mesh.samples.size() >= std::min<size_t>(count, 32), "samples: %zu of %zu triangles", mesh.samples.size(), count);
    }

    // some triangles that are nearly a sample each get two of them, and others none
    const auto all_the_same = [&](const size_t count) {
        mesh_t mesh = make_cloud(rng, count);
        for (size_t i = 3; i < mesh.positions.size(); ++i) mesh.positions[i] = mesh.positions[i % 3];
        mesh_sample(&mesh);
        return mesh;
    };
    for (const size_t count : {size_t{66}, size_t{75}, size_t{90}}) {
        const mesh_t mesh = all_the_same(count);
        double triangles = 0.0;
        for (const mesh_sample_t &s : mesh.samples) triangles += static_cast<double>(s.stands_for);
        CHECK(std::fabs(triangles / static_cast<double>(count) - 1.0) < 0.03 && mesh.samples.size() < 64, "samples: %zu of %zu equal triangles stand for %.1f",
              mesh.samples.size(), count, triangles);
    }

    // where every 16th triangle is a sample they don't come from the same place of every ring of 16
    mesh_t mesh = all_the_same(4096);
    size_t in_place[16] = {};
    for (const mesh_sample_t &s : mesh.samples) ++in_place[s.triangle % 16];
    const auto [fewest, most] = std::minmax_element(in_place, in_place + 16);
    CHECK(mesh.samples.size() == 256 && *fewest >= 12 && *most <= 20, "samples: %zu, from %zu to %zu of each place", mesh.samples.size(), *fewest, *most);

    // see-through triangles don't count, they are always drawn in tiles
    mesh = make_cloud(rng, 3000);
    mesh.blended_triangles = 2900;
    mesh_sample(&mesh);
    CHECK(!mesh.samples.empty() && mesh.samples.back().triangle < 100, "samples: one of them is see-through");
    mesh.blended_triangles = 3000;
    mesh_sample(&mesh);
    CHECK(mesh.samples.empty(), "samples: %zu where all triangles are see-through", mesh.samples.size());

    // broken places don't spoil it for the others, and neither do triangles without an area
    mesh = make_cloud(rng, 3000);
    const float broken[] = {std::numeric_limits<float>::quiet_NaN(), INFINITY, -INFINITY, 3e38f, 0.0f};
    for (size_t t = 0; t < 2500; ++t) {
        const float x = broken[t % 5];
        for (size_t k = 0; k < 3; ++k) mesh.positions[3 * t + k] = k == 0 || x == 0.0f ? vec3f_t{x, x, x} : mesh.positions[3 * t + k];
    }
    const auto all_of = [](mesh_t *some) {
        mesh_sample(some);
        double triangles = 0.0;
        for (const mesh_sample_t &s : some->samples) triangles += static_cast<double>(s.stands_for);
        return triangles;
    };
    double triangles = all_of(&mesh);
    CHECK(std::fabs(triangles / 3000.0 - 1.0) < 0.25, "samples: %zu stand for %.1f of 3000 triangles, most of them broken", mesh.samples.size(), triangles);
    mesh = make_cloud(rng, 3000);
    mesh.positions[3000] = {0, 0, 0};
    mesh.positions[3001] = {INFINITY, 0, 0};
    mesh.positions[3002] = {0, 1, 1};
    triangles = all_of(&mesh);
    CHECK(!std::isfinite(area_of(mesh, 1000)) && std::fabs(triangles / 3000.0 - 1.0) < 0.1, "samples: %zu stand for %.1f of 3000 triangles, one of them infinite", mesh.samples.size(), triangles);
    mesh.positions.assign(mesh.positions.size(), vec3f_t{1.0f, 2.0f, 3.0f});
    triangles = all_of(&mesh);
    CHECK(std::fabs(triangles / 3000.0 - 1.0) < 0.01, "samples: %zu stand for %.1f of 3000 triangles without an area", mesh.samples.size(), triangles);
}

/**
 * @brief so many sheets of n x n squares behind each other, they reach from -1 to 1
 */
mesh_t make_stack(const uint32_t sheets, const uint32_t n) {
    mesh_t mesh;
    for (uint32_t s = 0; s < sheets; ++s) {
        const uint32_t first = static_cast<uint32_t>(mesh.positions.size());
        for (uint32_t i = 0; i < (n + 1) * (n + 1); ++i) {
            const float x = static_cast<float>(i % (n + 1)) / static_cast<float>(n), y = static_cast<float>(i / (n + 1)) / static_cast<float>(n);
            mesh.positions.push_back({2.0f * x - 1.0f, 2.0f * y - 1.0f, 0.5f - 0.05f * static_cast<float>(s)});
        }
        for (uint32_t i = 0; i < n * n; ++i) {
            const uint32_t a = first + i / n * (n + 1) + i % n, c = a + n + 1;
            for (const uint32_t corner : {a, a + 1, c + 1, a, c + 1, c}) mesh.indexes.push_back(corner);
        }
    }
    mesh_sample(&mesh);
    return mesh;
}

/**
 * @brief one thread sorts a mesh into tiles where its triangles lie several layers deep, and draws it right away where they don't
 */
void test_guess() {
    constexpr uint32_t SIZE = 512;
    std::vector<float> depth(size_t{SIZE} * SIZE);
    render_state_t state(1);
    const tile_grid_t grid = tile_grid_t::make({0, 0, SIZE - 1, SIZE - 1}, 1);
    CHECK(grid.shift == TILE_SHIFT_BIG, "guess: the tiles are %d pixels wide", 1 << grid.shift);
    const auto frame_of = [&](const mesh_t &mesh, const mat4f_t &matrix) {
        const frame_t frame = make_depth_frame(mesh, matrix, mat4f_identity(), depth.data(), SIZE, &state.scratch);
        state.transform(frame, false, 0, mesh.vertex_count());
        return frame;
    };
    const auto pays = [&](const mesh_t &mesh, const mat4f_t &matrix) { return state.tiles_pay_off(frame_of(mesh, matrix), depth_policy_t{}, grid); };

    const mat4f_t whole = mat4f_identity();
    for (const uint32_t n : {1u, 5u, 40u}) {
        CHECK(!pays(make_stack(1, n), whole), "guess: tiles for a single sheet of %u x %u squares", n, n);
        CHECK(pays(make_stack(8, n), whole), "guess: no tiles for 8 sheets of %u x %u squares", n, n);
    }
    // next to the screen, and so small that there are more triangles than pixels
    const mesh_t stack = make_stack(8, 40);
    CHECK(!pays(stack, mat4f_translate(3.0f, 0.0f, 0.0f)), "guess: tiles for something that can't be seen");
    mat4f_t tiny = mat4f_identity();
    tiny.m[0][0] = tiny.m[1][1] = 0.03f;
    CHECK(!pays(stack, tiny), "guess: tiles for something tiny");
    // without samples nothing is known, and those of triangles that are gone don't count
    mesh_t other = stack;
    other.samples.clear();
    CHECK(!pays(other, whole), "guess: tiles without samples");
    other = stack;
    other.indexes.resize(3);
    CHECK(!pays(other, whole), "guess: tiles for a single triangle that is left");
    CHECK(!state.tiles_pay_off(frame_of(stack, whole), normals_policy_t{}, grid), "guess: tiles for colors that cost next to nothing");

    // that is how it gets drawn. a color is worth more than a depth, so fewer pixels have to be saved for it
    const auto draws_tiles = [&](const mesh_t &mesh, render_state_t &with) {
        with.tile_entries = 0;
        const frame_t frame = make_depth_frame(mesh, whole, mat4f_identity(), depth.data(), SIZE, &with.scratch);
        with.transform(frame, false, 0, mesh.vertex_count());
        with.draw(frame, depth_policy_t{}, grid, nullptr, nullptr);
        return with.tile_entries > 0;
    };
    render_state_t two(2);
    const mesh_t sheet = make_stack(1, 40);
    CHECK(draws_tiles(stack, state) && !draws_tiles(sheet, state) && draws_tiles(sheet, two), "guess: draw() doesn't listen to it");
    const tile_guess_t some = {5000.0f, 300.0f};
    tile_gain_t map, picture;
    map.add<depth_policy_t>(some, 4096.0f);
    picture.add<flat_policy_t<false>>(some, 4096.0f);
    CHECK(map.cost > 2.0f * picture.cost, "guess: the tiles of a picture cost %.0f, those of a shadow map %.0f", static_cast<double>(picture.cost), static_cast<double>(map.cost));

    const auto gain_of = [&](const frame_t &frame) {
        CHECK(state.bin(frame, depth_policy_t{}, grid) == 1, "guess: one thread has several lists of triangles");
        tile_gain_t gain;
        for (size_t tile = 0; tile < grid.count(); ++tile) {
            const tile_list_t &list = state.chunks[0].tiles[tile];
            if (list.entries.empty()) continue;
            const float pixels = pixels_of(grid.tile_rect(tile)), count = static_cast<float>(list.entries.size());
            gain.saved += std::max(list.area - depth_policy_t::NEAR_TO_FAR * pixels - 0.25f * count, 0.0f);
            gain.cost += 0.1f * pixels + 8.0f * count;
        }
        return gain;
    };

    // when every triangle is a sample they say what the lists of the tiles do
    std::mt19937 rng(37);
    int wrong = 0, with_layers = 0;
    for (int round = 0; round < 200; ++round) {
        mesh_t mesh = make_cloud(rng, static_cast<size_t>(random_int(rng, 1, 64)), -7.0f, 1.0f);
        for (vec3f_t &p : mesh.positions) p.z *= 0.3f;
        mesh_sample(&mesh);
        const frame_t frame = frame_of(mesh, whole);
        const tile_gain_t gain = state.guess_gain(frame, depth_policy_t{}, grid), real = gain_of(frame);
        with_layers += real.saved > 0.0f;
        // the lists may have the areas of small triangles from the look at 8 at once, whose last bits can be others
        wrong += std::fabs(gain.saved - real.saved) > 0.1f || std::fabs(gain.cost - real.cost) > 0.1f;
    }
    CHECK(wrong == 0 && with_layers > 40, "guess: %d of 200 differ from what is in the tiles, %d with several layers", wrong, with_layers);

    // and when they stand for many they come close to it
    for (const size_t count : {size_t{3000}, size_t{30000}}) {
        mesh_t mesh = make_cloud(rng, count, -6.0f, count < 10000 ? -2.0f : -3.5f);
        mesh_sample(&mesh);
        const frame_t frame = frame_of(mesh, whole);
        const tile_gain_t gain = state.guess_gain(frame, depth_policy_t{}, grid), real = gain_of(frame);
        CHECK(real.saved > 100000.0f && std::fabs(gain.saved / real.saved - 1.0f) < 0.15f && std::fabs(gain.cost / real.cost - 1.0f) < 0.4f,
              "guess: %.0f pixels saved for %.0f, in the tiles are %.0f for %.0f", static_cast<double>(gain.saved), static_cast<double>(gain.cost),
              static_cast<double>(real.saved), static_cast<double>(real.cost));
    }
    // one layer looks like one all over the place, there aren't several in some tiles and none in others
    const tile_gain_t one_layer = state.guess_gain(frame_of(make_stack(1, 100), whole), depth_policy_t{}, grid);
    CHECK(one_layer.saved < 0.16f * SIZE * SIZE, "guess: %.0f pixels saved for a single sheet of small squares", static_cast<double>(one_layer.saved));
    CHECK(std::all_of(state.guesses.begin(), state.guesses.end(), [](const tile_guess_t &g) { return g.area == 0.0f && g.triangles == 0.0f; }), "guess: something is left in a tile");
}

/**
 * @brief a triangle that stands for others spreads all of them over the places around it that are on the screen
 */
void test_spread() {
    std::mt19937 rng(41);
    const pixel_rect_t screen = {0, 0, 700, 500};
    const tile_grid_t grid = tile_grid_t::make(screen, 1);
    int wrong = 0, too_far = 0, left_out = 0, several = 0;
    for (int round = 0; round < 500; ++round) {
        const float width = static_cast<float>(random_int(rng, 4, 90)), height = static_cast<float>(random_int(rng, 4, 90));
        const float x = static_cast<float>(random_int(rng, 0, 600)), y = static_cast<float>(random_int(rng, 0, 400));
        const float stands_for = static_cast<float>(random_int(rng, 2, 200));
        const mesh_t mesh;
        std::vector<tile_guess_t> guesses(grid.count());
        frame_t frame{};
        frame.mesh = &mesh;
        guess_sink_t sink{frame, grid, guesses.data(), nullptr};
        sink.stands_for = stands_for;
        sink.add(0, {x, y, 0, 1}, {x + width, y, 0, 1}, {x, y + height, 0, 1});
        const float all = stands_for * 0.5f * width * height, reach = std::sqrt(all) + 1.0f;
        float area = 0.0f, triangles = 0.0f;
        int places = 0;
        for (size_t tile = 0; tile < grid.count(); ++tile) {
            area += guesses[tile].area;
            triangles += guesses[tile].triangles;
            if (guesses[tile].triangles == 0.0f) continue;
            ++places;
            const pixel_rect_t rect = grid.tile_rect(tile), &reached = sink.reached;
            left_out += rect.min_x >> grid.shift < reached.min_x || rect.min_x >> grid.shift > reached.max_x || rect.min_y >> grid.shift < reached.min_y ||
                        rect.min_y >> grid.shift > reached.max_y;
            const float mx = x + 0.5f * width, my = y + 0.5f * height;
            too_far += static_cast<float>(rect.min_x) > mx + reach || static_cast<float>(rect.max_x) < mx - reach - 1.0f ||
                       static_cast<float>(rect.min_y) > my + reach || static_cast<float>(rect.max_y) < my - reach - 1.0f;
        }
        several += places > 4;
        // all of it, but for what is off by a pixel at the sides of the box around the triangle
        wrong += std::fabs(triangles / stands_for - 1.0f) > 1e-4f || std::fabs(area / all - 1.0f) > 1e-4f;
    }
    CHECK(wrong == 0 && too_far == 0 && several > 200, "guess: %d of 500 triangles stand for something else, %d places are too far away, %d have more than 4",
          wrong, too_far, several);
    CHECK(left_out == 0, "guess: %d places will never be looked at", left_out);
}

// ---- pictures ----

enum : int { TEXTURES = 1, HOLES = 2, NORMAL_MAPS = 4, COLORS = 8, SHADOWS = 16 };

struct corner_t {
    float x, y, z;
};

/**
 * @brief a scene with many layers: triangles of all sizes all over the place, half of them once more later in the mesh in another
 *        material (exactly as far away, and with their corners in another order, which rounds the depth in another way), squares
 *        that overlap in one plane, and a floor that goes on behind the camera
 */
mesh_t make_layers(const int kind, const uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center(-1.0f, 1.0f), offset(-0.6f, 0.6f), far_offset(-2.5f, 2.5f), unit(0.2f, 1.0f), uv(-1.0f, 2.0f);
    std::vector<std::vector<corner_t>> faces;
    constexpr int TRIANGLES = 160;
    for (int t = 0; t < TRIANGLES; ++t) {
        const corner_t c = {center(rng), center(rng), center(rng)};
        auto &reach = t % 11 == 0 ? far_offset : offset;
        std::vector<corner_t> face(3);
        for (corner_t &p : face) p = {c.x + reach(rng), c.y + reach(rng), c.z + reach(rng)};
        faces.push_back(face);
    }
    for (int t = 0; t < TRIANGLES / 2; ++t) {
        std::vector<corner_t> face = faces[static_cast<size_t>(t)];
        if (t % 4 == 1) std::rotate(face.begin(), face.begin() + 1, face.end());
        if (t % 4 == 2) std::swap(face[1], face[2]);
        faces.push_back(face);
    }
    for (int i = 0; i < 14; ++i) {
        const float x = center(rng), y = center(rng), r = unit(rng) * 0.7f, z = 0.3f;
        faces.push_back({{x - r, y - r, z}, {x + r, y - r, z}, {x + r, y + r, z}, {x - r, y + r, z}});
    }
    faces.push_back({{-50.0f, -1.3f, 50.0f}, {50.0f, -1.3f, 50.0f}, {50.0f, -1.3f, -50.0f}, {-50.0f, -1.3f, -50.0f}});

    const char *materials[] = {"plain", "checker", "holes", "bumpy", "metal", "lamp"};
    std::string text, list;
    char line[200];
    int vertices = 0;
    for (size_t f = 0; f < faces.size(); ++f) {
        list += std::string("usemtl ") + materials[(f + f / TRIANGLES) % 6] + "\nf";
        for (const corner_t &p : faces[f]) {
            ++vertices;
            std::snprintf(line, sizeof(line), "v %f %f %f %f %f %f\nvt %f %f\n", p.x, p.y, p.z, unit(rng), unit(rng), unit(rng), uv(rng), uv(rng));
            text += line;
            std::snprintf(line, sizeof(line), " %d/%d", vertices, vertices);
            list += line;
        }
        list += "\n";
    }

    obj_model model{};
    CHECK(load_obj_text((text + list).c_str(), &model), "layers: parse failed");
    image_t checker, holes;
    checker.width = checker.height = holes.width = holes.height = 16;
    for (uint32_t i = 0; i < 256; ++i) {
        checker.pixels.push_back(((i / 16 + i % 16) / 3) % 2 ? 0xFFF0E0D0u : 0xFF306040u);
        // see-through in about every other place, and what is there is bright green
        const int x = static_cast<int>(i % 16) - 8, y = static_cast<int>(i / 16) - 8;
        holes.pixels.push_back(x * x + y * y < 30 ? 0x0000FF00u : 0xFFC03020u);
    }
    material_library_t library;
    library.images = {checker, holes, normal_map_from_heights(checker, 3.0f)};
    library.materials.resize(model.material_name_count);
    for (size_t i = 0; i < model.material_name_count; ++i) {
        const std::string name = model.material_names[i];
        material_t &m = library.materials[i];
        m.diffuse = {0.8f, 0.5f, 0.3f};
        if (name == "metal") m.surface = {1.0f, 0.2f, {0.0f, 0.0f, 0.0f}, -1, -1};
        if (name == "lamp") m.surface = {0.0f, 0.6f, {3.0f, 2.0f, 0.5f}, -1, -1}; // brighter than the screen can show
        if ((kind & TEXTURES) && (name == "checker" || name == "bumpy")) m.image = 0;
        if ((kind & HOLES) && name == "holes") {
            m.image = 1;
            m.alpha_cutoff = 0.5f;
        }
        if ((kind & NORMAL_MAPS) && name == "bumpy") m.normal_image = 2;
    }
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, 0.5f, &mesh), "layers: build failed");
    obj_free(&model);
    if (!(kind & COLORS)) {
        std::fill(mesh.colors.begin(), mesh.colors.end(), vec3f_t{0.8f, 0.7f, 0.6f});
        mesh.uniform_rgb = {0.8f, 0.7f, 0.6f};
        mesh.uniform_color = true;
    }
    CHECK(mesh.textured() == ((kind & (TEXTURES | HOLES | NORMAL_MAPS)) != 0) && mesh.has_cutouts() == ((kind & HOLES) != 0) &&
              mesh.normal_mapped() == ((kind & NORMAL_MAPS) != 0) && mesh.uniform_color == !(kind & COLORS),
          "layers: the mesh isn't what kind %d should be", kind);
    return mesh;
}

/**
 * @brief makes part a part of mesh, the triangles from first to last. they have the same vertices
 */
void take_triangles(const mesh_t &mesh, const size_t first, const size_t last, mesh_t *part) {
    const auto take = [&](const auto &all, auto *some, const size_t each) {
        if (all.empty()) return;
        some->assign(all.begin() + static_cast<ptrdiff_t>(first * each), all.begin() + static_cast<ptrdiff_t>((last + 1) * each));
    };
    take(mesh.indexes, &part->indexes, 3);
    take(mesh.face_normals, &part->face_normals, 1);
    take(mesh.face_colors, &part->face_colors, 1);
    take(mesh.triangle_textures, &part->triangle_textures, 1);
    take(mesh.triangle_normal_maps, &part->triangle_normal_maps, 1);
    take(mesh.triangle_surfaces, &part->triangle_surfaces, 1);
    take(mesh.triangle_sides, &part->triangle_sides, 1);
    mesh_sample(part);
}

/**
 * @brief a mesh gives the same colors and depths to the bit whether it gets drawn at once, in two parts (the second one meets
 *        the depths of the first), or with a call for every triangle, which draws them in order whatever is behind each other
 */
void test_pictures(const shade_mode_t shade) {
    struct view_t {
        float distance, yaw, pitch;
    };
    struct case_t {
        const char *name;
        int kind;
        uint32_t width, height;
        std::vector<view_t> views;
    };
    // outside, close, and in the middle of it with the floor behind the camera
    const view_t outside = {4.0f, 0.5f, 0.3f}, close = {1.7f, 2.2f, -0.2f}, inside = {0.0f, 1.0f, 0.1f}, far_away = {14.0f, 0.5f, 0.1f};
    const case_t cases[] = {
        {"plain", 0, 200, 140, {outside, close, inside}},
        {"colors, shadows", COLORS | SHADOWS, 200, 140, {outside, close, inside}},
        {"textures", TEXTURES, 200, 140, {outside, close, inside}},
        {"holes, colors", TEXTURES | HOLES | COLORS, 200, 140, {outside, close, inside}},
        {"holes, shadows", TEXTURES | HOLES | SHADOWS, 200, 140, {outside, close, inside}},
        {"normal maps, holes", TEXTURES | HOLES | NORMAL_MAPS, 200, 140, {outside, close, inside}},
        {"normal maps, colors, shadows", TEXTURES | NORMAL_MAPS | COLORS | SHADOWS, 200, 140, {outside, close, inside}},
        // narrow tiles, and a screen that is big enough for large ones
        {"narrow", TEXTURES | HOLES, 65, 34, {outside, inside}},
        {"low", TEXTURES | HOLES, 130, 3, {close, inside}},
        {"one pixel", TEXTURES | HOLES, 1, 1, {close}},
        {"big", TEXTURES | HOLES, 1100, 1000, {far_away}},
    };

    const mat4f_t model = mat4f_identity();
    const color_t background = 0xFF203040u;
    renderer_t one(1), three(3), all(0);
    int pictures = 0, wrong = 0;
    for (const case_t &c : cases) {
        const mesh_t mesh = make_layers(c.kind, 11);
        const size_t triangles = mesh.triangle_count();
        mesh_t first = mesh, second = mesh, single = mesh, without_samples = mesh;
        without_samples.samples.clear();
        take_triangles(mesh, 0, triangles / 3, &first);
        take_triangles(mesh, triangles / 3 + 1, triangles - 1, &second);

        render_settings_t settings;
        settings.shade = shade;
        shadow_map_t map;
        for (const view_t &view : c.views) {
            camera_t camera;
            camera.distance = view.distance;
            camera.yaw = view.yaw;
            camera.pitch = view.pitch;
            if (c.kind & SHADOWS) {
                CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 3.0f, 256), "layers: no shadow map");
                one.render_shadow_map(&map, &mesh, &model);
                settings.shadows = &map;
            }
            for (const uint8_t samples : {uint8_t{1}, uint8_t{MSAA_SAMPLES}}) {
                settings.msaa = samples;
                buffers_t expected(c.width, c.height);
                for (size_t t = 0; t < triangles; ++t) {
                    take_triangles(mesh, t, t, &single);
                    one.render_mesh(expected.fb, expected.db, &single, &model, &camera, &settings, t == 0 ? &background : nullptr);
                }
                const size_t pixels = static_cast<size_t>(c.width) * c.height;
                const auto compare = [&](const char *how, renderer_t &renderer, const bool parts, const mesh_t &all_of_it) {
                    buffers_t got(c.width, c.height);
                    // garbage first, the clear has to reach every pixel
                    std::fill_n(got.fb->buffer, pixels, 0xDEADBEEFu);
                    std::fill_n(got.db->buffer, pixels, -1.0f);
                    renderer.render_mesh(got.fb, got.db, parts ? &first : &all_of_it, &model, &camera, &settings, &background);
                    if (parts) renderer.render_mesh(got.fb, got.db, &second, &model, &camera, &settings, nullptr);
                    ++pictures;
                    if (std::memcmp(got.fb->buffer, expected.fb->buffer, pixels * sizeof(uint32_t)) == 0 &&
                        std::memcmp(got.db->buffer, expected.db->buffer, pixels * sizeof(float)) == 0) {
                        return;
                    }
                    size_t colors = 0, depths = 0;
                    for (size_t p = 0; p < pixels; ++p) {
                        colors += got.fb->buffer[p] != expected.fb->buffer[p];
                        depths += got.db->buffer[p] != expected.db->buffer[p];
                    }
                    if (++wrong <= 8) printf("    differs: %s, %s, msaa %d, distance %.1f: %zu colors, %zu depths\n", c.name, how, samples, view.distance, colors, depths);
                };
                compare("1 thread", one, false, mesh);
                compare("1 thread, right away", one, false, without_samples);
                compare("1 thread in two parts", one, true, mesh);
                compare("3 threads", three, false, mesh);
                compare("all threads in two parts", all, true, mesh);
            }
        }
    }
    CHECK(wrong == 0, "visible first: %d of %d pictures with %s shading differ from those drawn triangle by triangle", wrong, pictures, shade_mode_name(shade));
}

/**
 * @brief a shadow map is the same to the bit whether its triangles are drawn from near to far, all at once or in two parts, or with
 *        a call for every one of them, which draws them in mesh order
 */
void test_shadow_maps() {
    const mat4f_t model = mat4f_identity();
    renderer_t one(1), three(3), all(0);
    lighting_t lighting;
    lighting.count = 1;
    lighting.lights[0].follow_camera = false;
    int maps = 0, wrong = 0;
    size_t covered = 0;
    for (const int kind : {0, TEXTURES | HOLES}) {
        const mesh_t mesh = make_layers(kind, 12);
        const size_t triangles = mesh.triangle_count();
        mesh_t first = mesh, second = mesh, single = mesh, without_samples = mesh;
        without_samples.samples.clear();
        take_triangles(mesh, 0, triangles / 3, &first);
        take_triangles(mesh, triangles / 3 + 1, triangles - 1, &second);
        // tiles that are cut off at the borders, and a map that is big enough for large ones
        for (const uint32_t size : {33u, 200u, 1030u}) {
            // all of the scene, and its middle: there triangles get cut off where they reach out of the map towards the light
            for (const float radius : {3.0f, 0.4f}) {
                lighting.lights[0].direction = radius > 1.0f ? vec3f_t{0.4f, 0.8f, 0.5f} : vec3f_t{-0.6f, 0.3f, 0.7f};
                const auto draw = [&](shadow_map_t *map, const auto &render) {
                    CHECK(shadow_map_aim(map, lighting, 0, camera_t{}, {0.0f, 0.0f, 0.0f}, radius, size), "layers: no shadow map");
                    render(map);
                };
                shadow_map_t expected;
                draw(&expected, [&](shadow_map_t *map) {
                    for (size_t t = 0; t < triangles; ++t) {
                        take_triangles(mesh, t, t, &single);
                        one.render_shadow_map(map, &single, &model);
                    }
                });
                covered += static_cast<size_t>(std::count_if(expected.depth.begin(), expected.depth.end(), [](const float z) { return z != INFINITY; })) * 100 / expected.depth.size();
                const auto compare = [&](const char *how, renderer_t &renderer, const bool parts, const mesh_t &all_of_it) {
                    shadow_map_t got;
                    draw(&got, [&](shadow_map_t *map) {
                        renderer.render_shadow_map(map, parts ? &first : &all_of_it, &model);
                        if (parts) renderer.render_shadow_map(map, &second, &model);
                    });
                    ++maps;
                    if (std::memcmp(got.depth.data(), expected.depth.data(), expected.depth.size() * sizeof(float)) == 0) return;
                    size_t texels = 0;
                    for (size_t i = 0; i < expected.depth.size(); ++i) texels += got.depth[i] != expected.depth[i];
                    ++wrong;
                    printf("    differs: %s, kind %d, size %u, radius %.1f: %zu texels\n", how, kind, size, radius, texels);
                };
                compare("1 thread", one, false, mesh);
                compare("1 thread, right away", one, false, without_samples);
                compare("1 thread in two parts", one, true, mesh);
                compare("3 threads", three, false, mesh);
                compare("all threads in two parts", all, true, mesh);
            }
        }
    }
    CHECK(wrong == 0, "visible first: %d of %d shadow maps differ from those drawn triangle by triangle", wrong, maps);
    CHECK(covered > 12 * 50, "visible first: the shadow maps are nearly empty, %zu %% of them are covered", covered / 12);
}

} // namespace

/**
 * @brief first what can be seen, then the colors
 */
void run_visible_first_tests() {
    test_tiles();
    test_marks();
    test_owners();
    test_order();
    test_farthest();
    test_samples();
    test_guess();
    test_spread();
    for (const shade_mode_t shade : {SHADE_PBR, SHADE_SMOOTH, SHADE_FLAT}) test_pictures(shade);
    test_shadow_maps();
}
