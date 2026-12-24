#pragma once

/**
 * @file
 * @brief what a tile needs to find out which triangle can be seen at every pixel before any of them gets its color, see
 *        render_detail::draw_tile_visible_first()
 */

#include "../rasterizer/simd/triangle_shaded_avx2.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace openrast::render_detail {

// no tile is wider or higher than that
constexpr int32_t LARGEST_TILE = 64;

/**
 * @brief the pixels of a tile a triangle was drawn to: a rectangle around them, seen from the first pixel of the tile
 */
struct seen_pixels_t {
    uint8_t min_x, min_y, max_x, max_y;
};
constexpr seen_pixels_t NOT_SEEN = {255, 255, 0, 0};

/**
 * @brief a bit for every column and every row of a tile where a triangle was drawn to
 */
struct seen_marks_t {
    uint64_t columns = 0;
    uint64_t rows = 0;

    /**
     * @param x, y the first of 8 pixels, seen from the first pixel of the tile
     * @param pixels a bit for each of them, those beyond the tile have to be 0
     */
    __always_inline void add(const int32_t x, const int32_t y, const uint32_t pixels) {
        columns |= static_cast<uint64_t>(pixels) << x;
        rows |= uint64_t{1} << y;
    }

    seen_pixels_t pixels() const {
        if (rows == 0) return NOT_SEEN;
        const auto first = [](const uint64_t bits) { return static_cast<uint8_t>(__builtin_ctzll(bits)); };
        const auto last = [](const uint64_t bits) { return static_cast<uint8_t>(63 - __builtin_clzll(bits)); };
        return {first(columns), first(rows), last(columns), last(rows)};
    }
};

/**
 * @brief which triangle can be seen at every pixel of a tile, or at every msaa sample: its number among those of the tile
 */
class tile_owners_t {
public:
    static constexpr int32_t NOBODY = -1;

    /**
     * @brief starts with a tile, nobody has a pixel of it yet
     */
    void reset(const openrast::simd::pixel_rect_t &rect, const int samples) {
        if (samples > planes_) {
            numbers_.reset(new int32_t[static_cast<size_t>(samples) * PLANE]);
            planes_ = samples;
        }
        min_x_ = rect.min_x;
        min_y_ = rect.min_y;
        const size_t rows = static_cast<size_t>(rect.max_y - rect.min_y + 1);
        for (int s = 0; s < samples; ++s) std::fill_n(numbers_.get() + static_cast<size_t>(s) * PLANE, rows * ROW, NOBODY);
    }

    /**
     * @return who has sample s of the 8 pixels from x, y on. beyond the tile that is nobody
     */
    __always_inline __m256i load(const int32_t x, const int32_t y, const int s) const {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(at(x, y, s)));
    }

    __always_inline void store(const int32_t x, const int32_t y, const int s, const __m256i mask, const __m256i number) {
        auto *to = reinterpret_cast<__m256i *>(at(x, y, s));
        _mm256_storeu_si256(to, _mm256_blendv_epi8(_mm256_loadu_si256(to), number, mask));
    }

private:
    // a row goes on for 8 pixels beyond the tile, so 8 pixels from anywhere in the tile on can be read and written
    static constexpr size_t ROW = LARGEST_TILE + 8;
    static constexpr size_t PLANE = ROW * LARGEST_TILE;

    __always_inline int32_t *at(const int32_t x, const int32_t y, const int s) const {
        return numbers_.get() + static_cast<size_t>(s) * PLANE + static_cast<size_t>(y - min_y_) * ROW + static_cast<size_t>(x - min_x_);
    }

    std::unique_ptr<int32_t[]> numbers_;
    int planes_ = 0;
    int32_t min_x_ = 0, min_y_ = 0;
};

/**
 * @brief how far away the farthest pixel is in each block of 8 x 8 pixels of a tile: what is even farther away can't be seen there
 */
class tile_depth_t {
public:
    /**
     * @param samples per pixel in target
     * @param cleared nothing has been drawn to the tile yet
     */
    tile_depth_t(const openrast::simd::sample_target_t &target, const int samples, const openrast::simd::pixel_rect_t &rect, const bool cleared)
        : target_(target), rect_(rect), samples_(samples), changed_(cleared ? 0 : ~uint64_t{0}) {
        std::fill_n(farthest_, BLOCKS * BLOCKS, INFINITY);
    }

    /**
     * @param bounds pixels of the tile
     * @return whether everything that is at least that far away is hidden there
     */
    __always_inline bool hides(const openrast::simd::pixel_rect_t &bounds, const float nearest) {
        const int32_t x1 = (bounds.max_x - rect_.min_x) >> 3, y1 = (bounds.max_y - rect_.min_y) >> 3;
        for (int32_t y = (bounds.min_y - rect_.min_y) >> 3; y <= y1; ++y) {
            for (int32_t x = (bounds.min_x - rect_.min_x) >> 3; x <= x1; ++x) {
                // pixels only get nearer, so what was hidden stays hidden
                const int block = y * BLOCKS + x;
                if (nearest > farthest_[block]) continue;
                if (!(changed_ >> block & 1)) return false;
                look_at(block);
                if (!(nearest > farthest_[block])) return false;
            }
        }
        return true;
    }

    /**
     * @brief something was drawn there
     */
    __always_inline void change(const seen_pixels_t &pixels) {
        const uint64_t row = (uint64_t{2} << (pixels.max_x >> 3)) - (uint64_t{1} << (pixels.min_x >> 3));
        for (int y = pixels.min_y >> 3; y <= pixels.max_y >> 3; ++y) changed_ |= row << (y * BLOCKS);
    }

    /**
     * @return how far away the farthest pixel of the tile is
     */
    float farthest() {
        float all = -INFINITY;
        for (int y = 0; y <= (rect_.max_y - rect_.min_y) >> 3; ++y) {
            for (int x = 0; x <= (rect_.max_x - rect_.min_x) >> 3; ++x) {
                const int block = y * BLOCKS + x;
                if (changed_ >> block & 1) look_at(block);
                all = std::max(all, farthest_[block]);
                if (all == INFINITY) return all;
            }
        }
        return all;
    }

private:
    static constexpr int BLOCKS = LARGEST_TILE / 8;

    void look_at(const int block) {
        using namespace openrast::simd;
        const int32_t x = rect_.min_x + block % BLOCKS * 8, y = rect_.min_y + block / BLOCKS * 8;
        const int32_t last = std::min(y + 7, rect_.max_y);
        const bool whole = x + 7 <= rect_.max_x;
        const __m256i inside = _mm256_cmpgt_epi32(_mm256_set1_epi32(rect_.max_x - x + 1), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        __m256 most = _mm256_set1_ps(-INFINITY);
        for (int s = 0; s < samples_; ++s) {
            const float *from = target_.depth + static_cast<size_t>(s) * target_.plane + static_cast<size_t>(y) * target_.stride + static_cast<size_t>(x);
            for (int32_t row = y; row <= last; ++row, from += target_.stride) most = _mm256_max_ps(most, load_lanes(from, inside, whole));
        }
        // lanes beyond the tile are 0 then, which can only be too far away
        __m128 half = _mm_max_ps(_mm256_castps256_ps128(most), _mm256_extractf128_ps(most, 1));
        half = _mm_max_ps(half, _mm_movehl_ps(half, half));
        farthest_[block] = _mm_cvtss_f32(_mm_max_ss(half, _mm_movehdup_ps(half)));
        changed_ &= ~(uint64_t{1} << block);
    }

    const openrast::simd::sample_target_t target_;
    const openrast::simd::pixel_rect_t rect_;
    const int samples_;
    uint64_t changed_; // a bit for every block that has to be looked at again
    float farthest_[BLOCKS * BLOCKS];
};

/**
 * @brief a triangle of a tile, waiting for its turn
 */
struct tile_triangle_t {
    float nearest;  // none of its pixels is nearer
    uint32_t entry; // see tile_list_t
    uint32_t chunk; // where it comes from
    uint32_t next;  // the one after it, see depth_order_t
};

/**
 * @brief triangles roughly from near to far: sorted into ranges of depths, and inside of a range they stay in the order they came in
 */
class depth_order_t {
public:
    static constexpr uint32_t NONE = ~0u;

    /**
     * @param low, high of the nearest depths of all triangles
     */
    depth_order_t(tile_triangle_t *triangles, const uint32_t count, const float low, const float high) {
        const float scale = static_cast<float>(RANGES) / (high - low);
        // from the last to the first, each one goes in front of those that are there
        for (uint32_t i = count; i-- > 0;) {
            // nan when all are at the same depth
            const float at = (triangles[i].nearest - low) * scale;
            const int range = at < static_cast<float>(RANGES - 1) ? static_cast<int>(at) : RANGES - 1;
            const bool empty = !(used_ >> range & 1);
            triangles[i].next = empty ? NONE : first_[range];
            nearest_[range] = empty ? triangles[i].nearest : std::min(nearest_[range], triangles[i].nearest);
            first_[range] = i;
            used_ |= uint64_t{1} << range;
        }
    }

    /**
     * @param nearest gets the nearest depth of the triangles that are left, those of all ranges to come included
     * @return the first triangle of the next range, NONE when there is none left
     */
    uint32_t next_range(float *nearest) {
        if (used_ == 0) return NONE;
        const int range = __builtin_ctzll(used_);
        used_ &= used_ - 1;
        *nearest = nearest_[range];
        return first_[range];
    }

private:
    static constexpr int RANGES = 64;
    uint64_t used_ = 0; // a bit for every range with triangles
    uint32_t first_[RANGES];
    float nearest_[RANGES];
};

} // namespace openrast::render_detail
