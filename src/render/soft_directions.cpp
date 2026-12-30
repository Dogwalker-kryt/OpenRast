/**
 * @file
 * @brief where soft shadows look at the meshes from: the sphere around them gets cut into parts, small ones where much light
 *        comes from, and the middle of the light in each of them is a direction
 */

#include "environment_sample.hpp"
#include "soft_shadows_detail.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>

namespace openrast {

using namespace render_detail;

namespace {

// the sphere consists of these cells, all of the same size: rows of the same height along an axis. it is slanted, because around
// an upright one whole rows of directions would get past the edge of a table at the same time
constexpr size_t ROWS = 64, COLUMNS = 128, CELLS = ROWS * COLUMNS;
constexpr vec3f_t AXIS = {0.8017837f, 0.5345225f, 0.2672612f}; // (3, 2, 1) with the length 1

// this part of the weight of a cell is the same for all of them, the rest follows the light
constexpr double EVEN = 0.3;

// a direction finds what is in the way in a cone with this part of the radius that the light around it has. a depth map knows
// nothing of what is behind the first thing the light meets, so in a wide cone some light seems to get past the walls of closed
// things. a bit of noise is better than that, more directions take it away
constexpr double NARROWER = 0.65;

/**
 * @brief the directions to the middles of the cells
 */
class cell_middles_t {
public:
    cell_middles_t() : axis_{0.0, static_cast<double>(AXIS.x), static_cast<double>(AXIS.y), static_cast<double>(AXIS.z)} {
        for (size_t y = 0; y < ROWS; ++y) {
            up_[y] = 1.0 - (2.0 * static_cast<double>(y) + 1.0) / static_cast<double>(ROWS);
            across_[y] = std::sqrt(1.0 - up_[y] * up_[y]);
        }
        const soft_along_t along = soft_along(AXIS);
        for (size_t x = 0; x < COLUMNS; ++x) {
            const double angle = 2.0 * 3.141592653589793 * (static_cast<double>(x) + 0.5) / static_cast<double>(COLUMNS), c = std::cos(angle), s = std::sin(angle);
            around_[x][0] = 0.0;
            around_[x][1] = c * static_cast<double>(along.first.x) + s * static_cast<double>(along.second.x);
            around_[x][2] = c * static_cast<double>(along.first.y) + s * static_cast<double>(along.second.y);
            around_[x][3] = c * static_cast<double>(along.first.z) + s * static_cast<double>(along.second.z);
        }
    }

    /**
     * @return 0, then x, y and z
     */
    __m256d at(const size_t row, const size_t column) const {
        return _mm256_fmadd_pd(_mm256_load_pd(axis_), _mm256_set1_pd(up_[row]), _mm256_mul_pd(_mm256_load_pd(around_[column]), _mm256_set1_pd(across_[row])));
    }

private:
    alignas(32) double axis_[4];
    alignas(32) double around_[COLUMNS][4]; // at right angles to the axis
    std::array<double, ROWS> up_, across_;  // how far along each of them
};

/**
 * @brief how bright the light from every cell is, row by row
 */
std::vector<double> light_of_cells(const environment_t &environment, const cell_middles_t &middles) {
    // without the detail that is smaller than a cell
    const __m256 roughness = _mm256_set1_ps(0.15f);
    std::vector<double> light(CELLS);
    for (size_t i = 0; i < CELLS; i += 8) {
        alignas(32) float d[3][8], gray[8];
        for (size_t lane = 0; lane < 8; ++lane) {
            alignas(32) double middle[4];
            _mm256_store_pd(middle, middles.at(i / COLUMNS, i % COLUMNS + lane));
            for (size_t k = 0; k < 3; ++k) d[k][lane] = static_cast<float>(middle[k + 1]);
        }
        const rgb8_t c = environment_reflection(environment, _mm256_load_ps(d[0]), _mm256_load_ps(d[1]), _mm256_load_ps(d[2]), roughness, true);
        const __m256 sum = _mm256_fmadd_ps(c.r, _mm256_set1_ps(0.2126f), _mm256_fmadd_ps(c.g, _mm256_set1_ps(0.7152f), _mm256_mul_ps(c.b, _mm256_set1_ps(0.0722f))));
        _mm256_store_ps(gray, sum);
        for (size_t lane = 0; lane < 8; ++lane) light[i + lane] = static_cast<double>(gray[lane]);
    }
    return light;
}

/**
 * @brief some rows and columns of the cells, and the best way to cut them into two parts
 */
struct sphere_part_t {
    size_t top, bottom, left, right; // the row bottom and the column right don't belong to it any more
    double gain = 0.0;               // see find_cut(), 0 = there is nothing to cut
    size_t row = 0, column = 0;      // the cut goes above this row, or when that is 0 left of this column
};

/**
 * @brief what the cells of any part add up to: their weights, and the directions to them times their weights
 */
class sphere_sums_t {
public:
    sphere_sums_t(const std::vector<double> &weights, const cell_middles_t &middles) : sums_((ROWS + 1) * WIDTH * 4, 0.0) {
        for (size_t y = 0; y < ROWS; ++y) {
            __m256d row = _mm256_setzero_pd();
            for (size_t x = 0; x < COLUMNS; ++x) {
                const __m256d cell = _mm256_blend_pd(middles.at(y, x), _mm256_set1_pd(1.0), 1);
                row = _mm256_fmadd_pd(cell, _mm256_set1_pd(weights[y * COLUMNS + x]), row);
                _mm256_storeu_pd(&sums_[((y + 1) * WIDTH + x + 1) * 4], _mm256_add_pd(row, before(y, x + 1)));
            }
        }
    }

    /**
     * @return the sum of the weights, then x, y and z of that of the directions
     */
    __m256d of(const size_t top, const size_t bottom, const size_t left, const size_t right) const {
        return _mm256_add_pd(_mm256_sub_pd(before(bottom, right), before(top, right)), _mm256_sub_pd(before(top, left), before(bottom, left)));
    }
    __m256d of(const sphere_part_t &part) const { return of(part.top, part.bottom, part.left, part.right); }

private:
    static constexpr size_t WIDTH = COLUMNS + 1;
    std::vector<double> sums_; // for every corner of the cells that of all cells above it and left of it

    __m256d before(const size_t row, const size_t column) const { return _mm256_loadu_pd(&sums_[(row * WIDTH + column) * 4]); }
};

/**
 * @brief finds the cut that brings the cells closest to the middle of the part they are in. what counts is the sum of the squares
 *        of their distances. all directions are 1 long, so that is the sum of the weights minus the square of the length of the sum
 *        of the directions over the sum of the weights
 */
void find_cut(const sphere_sums_t &sums, sphere_part_t *part) {
    const auto together = [](const __m256d sum) {
        alignas(32) double s[4];
        _mm256_store_pd(s, sum);
        return s[0] > 0.0 ? (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]) / s[0] : 0.0;
    };
    const __m256d all = sums.of(*part);
    const double uncut = together(all);
    part->gain = 0.0;
    const auto look = [&](const __m256d first, const size_t row, const size_t column) {
        const double gain = together(first) + together(_mm256_sub_pd(all, first)) - uncut;
        if (!(gain > part->gain)) return;
        part->gain = gain;
        part->row = row;
        part->column = column;
    };
    for (size_t row = part->top + 1; row < part->bottom; ++row) look(sums.of(part->top, row, part->left, part->right), row, 0);
    for (size_t column = part->left + 1; column < part->right; ++column) look(sums.of(part->top, part->bottom, part->left, column), 0, column);
}

/**
 * @brief cuts the sphere until there are count parts, always where it helps the most: the parts get small where much light comes
 *        from, and about as wide as high
 */
std::vector<sphere_part_t> cut_sphere(const sphere_sums_t &sums, const size_t count) {
    std::vector<sphere_part_t> parts = {{0, ROWS, 0, COLUMNS}};
    find_cut(sums, &parts[0]);
    // a heap: the part with the best cut is always the first one
    const auto worse = [](const sphere_part_t &a, const sphere_part_t &b) { return std::tie(a.gain, b.top, b.left) < std::tie(b.gain, a.top, a.left); };
    while (parts.size() < count && parts[0].gain > 0.0) {
        std::pop_heap(parts.begin(), parts.end(), worse);
        sphere_part_t first = parts.back(), second = first;
        if (first.row > 0) {
            first.bottom = second.top = first.row;
        } else {
            first.right = second.left = first.column;
        }
        find_cut(sums, &first);
        find_cut(sums, &second);
        parts.back() = first;
        std::push_heap(parts.begin(), parts.end(), worse);
        parts.push_back(second);
        std::push_heap(parts.begin(), parts.end(), worse);
    }
    std::sort(parts.begin(), parts.end(), [](const sphere_part_t &a, const sphere_part_t &b) { return std::tie(a.top, a.left) < std::tie(b.top, b.left); });
    return parts;
}

} // namespace

namespace render_detail {

std::vector<soft_direction_t> soft_pick_directions(const environment_t &environment, const float turn, const size_t count) {
    const cell_middles_t middles;
    std::vector<double> light = light_of_cells(environment, middles);
    double all = 0.0;
    for (const double v : light) all += v;
    // no light at all counts as light from everywhere
    if (!(all > 0.0)) {
        std::fill(light.begin(), light.end(), 1.0);
        all = static_cast<double>(CELLS);
    }
    std::vector<double> weights(CELLS);
    const double to_share = static_cast<double>(CELLS) / all;
    for (size_t i = 0; i < CELLS; ++i) weights[i] = EVEN + (1.0 - EVEN) * light[i] * to_share;
    const sphere_sums_t by_weight(weights, middles), by_light(light, middles);

    const float turn_cos = std::cos(turn), turn_sin = std::sin(turn);
    constexpr double PER_CELL = 1.0 / static_cast<double>(CELLS);
    std::vector<soft_direction_t> out;
    for (const sphere_part_t &part : cut_sphere(by_weight, count)) {
        alignas(32) double sum[4];
        _mm256_store_pd(sum, by_light.of(part));
        const bool dark = sum[0] < 1e-9 * all; // the sums are differences of big ones, so where there is none a tiny bit can be left
        if (dark) _mm256_store_pd(sum, by_weight.of(part));
        const double length = std::sqrt(sum[1] * sum[1] + sum[2] * sum[2] + sum[3] * sum[3]);
        const vec3f_t d = {static_cast<float>(sum[1] / length), static_cast<float>(sum[2] / length), static_cast<float>(sum[3] / length)};
        soft_direction_t o;
        o.direction = {turn_cos * d.x + turn_sin * d.z, d.y, turn_cos * d.z - turn_sin * d.x};
        // light from several directions does as much for a surface as the sum of them, which is a bit shorter than their lengths
        o.light = dark ? 0.0f : static_cast<float>(length * PER_CELL);
        o.size = static_cast<float>(static_cast<double>((part.bottom - part.top) * (part.right - part.left)) * PER_CELL);
        // in a circle the mean of the squares of the distances to the middle is half the square of the radius. cells aren't points,
        // each of them is as big as a circle with this square of the radius
        const double mean = length / sum[0], cell = 4.0 * PER_CELL;
        o.radius = static_cast<float>(NARROWER * std::sqrt(2.0 * std::max(1.0 - mean * mean, 0.0) + cell));
        out.push_back(o);
    }
    return out;
}

} // namespace render_detail

} // namespace openrast
