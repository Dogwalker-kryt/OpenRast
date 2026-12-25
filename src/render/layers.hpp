#pragma once

/**
 * @file
 * @brief everything see-through in a tile, pixel by pixel: every surface that something can be seen through is a layer there. they come in
 *        any order and wait until all of them are known, then they get mixed from the farthest to the nearest, see blended.hpp
 */

#include "../rasterizer/simd/triangle_shaded_avx2.hpp"
#include "visible_first.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace openrast::render_detail {

// a pixel has room for that many. the farthest ones are left out when there are more, not much can be seen of them then
constexpr int MOST_LAYERS = 255;

/**
 * @brief the layers of a tile. layer n of all its pixels lies in plane n of each of the buffers
 */
class tile_layers_t {
public:
    /**
     * @brief starts with a tile. the one before has to be mixed already, so there are no layers yet
     * @param samples of every pixel
     */
    void begin(const openrast::simd::pixel_rect_t &rect, const int samples) {
        rect_ = rect;
        if (!counts_) counts_.reset(new uint8_t[PLANE]());
        if (room_ == 0 || samples > samples_) make_planes(std::max(room_, FIRST_ROOM), std::max(samples, samples_));
    }

    /**
     * @brief whether one of some of the 8 pixels from x, y on has no room for another layer, see make_room()
     */
    __always_inline bool full(const int32_t x, const int32_t y, const __m256i some) const {
        const __m256i no_room = _mm256_cmpgt_epi32(counts(at(x, y)), _mm256_set1_epi32(room_ - 1));
        return _mm256_testz_si256(no_room, some) == 0;
    }

    /**
     * @brief makes room for a layer at some of the 8 pixels from x, y on. the buffers can move, and layers can be another one's number
     *        afterwards: nobody may be about to write a color
     * @param pass, z see add()
     * @return those that have got room. the others have MOST_LAYERS nearer ones already
     */
    template <int S>
    __m256i make_room(const int32_t x, const int32_t y, const __m256i some, const __m256i *pass, const __m256 *z) {
        if (room_ < MOST_LAYERS) {
            make_planes(std::min(room_ * 2, MOST_LAYERS), samples_);
            return some;
        }
        alignas(32) int32_t with_room[8];
        alignas(32) float new_depth[8];
        __m256 nearest = _mm256_set1_ps(INFINITY);
        for (int s = 0; s < S; ++s) nearest = _mm256_min_ps(nearest, _mm256_blendv_ps(nearest, z[s], _mm256_castsi256_ps(pass[s])));
        _mm256_store_ps(new_depth, nearest);
        _mm256_store_si256(reinterpret_cast<__m256i *>(with_room), some);
        for (size_t lane = 0; lane < 8; ++lane) {
            const size_t pixel = at(x, y) + lane;
            if (with_room[lane] != 0 && counts_[pixel] == MOST_LAYERS && !leave_out_farthest<S>(pixel, new_depth[lane])) with_room[lane] = 0;
        }
        return _mm256_load_si256(reinterpret_cast<const __m256i *>(with_room));
    }

    /**
     * @brief adds a layer to some of the 8 pixels from x, y on, which have room for it
     * @tparam S samples of every pixel
     * @param some a mask, not 0
     * @param pass which samples it covers
     * @param z how far away it is there
     * @param alpha how much it hides, from 0 to 1
     * @param color packed ARGB. null when it comes later, then the returned numbers say where in colors() it belongs
     */
    template <int S>
    __always_inline __m256i add(const int32_t x, const int32_t y, const __m256i some, const __m256i *pass, const __m256 *z, const __m256 alpha,
                                const __m256i *color) {
        const size_t pixel = at(x, y);
        const __m256i number = counts(pixel); // that of the new layer, for each of them
        const auto columns = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(some)));
        columns_[y - rect_.min_y] |= static_cast<uint64_t>(columns) << (x - rect_.min_x);

        alignas(32) int32_t numbers[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(numbers), number);
        // mostly all of them have as many layers as the others
        for (uint32_t left = columns; left != 0;) {
            const int32_t n = numbers[__builtin_ctz(left)];
            const __m256i same = _mm256_and_si256(some, _mm256_cmpeq_epi32(number, _mm256_set1_epi32(n)));
            const size_t to = static_cast<size_t>(n) * PLANE + pixel;
            using openrast::simd::store_lanes;
            if (color) store_lanes(colors_.get() + to, same, *color, true);
            store_lanes(alphas_.get() + to, same, alpha, true);
            for (int s = 0; s < S; ++s) {
                store_lanes(depths_.get() + depth_plane(s) + to, same, _mm256_blendv_ps(_mm256_set1_ps(INFINITY), z[s], _mm256_castsi256_ps(pass[s])), true);
            }
            left &= ~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(same)));
        }

        // one more for each of them
        const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(some), _mm256_extracti128_si256(some, 1));
        auto *count = reinterpret_cast<__m128i *>(counts_.get() + pixel);
        _mm_storel_epi64(count, _mm_sub_epi8(_mm_loadl_epi64(count), _mm_packs_epi16(words, words)));

        const __m256i first = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(pixel)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        return _mm256_add_epi32(_mm256_mullo_epi32(number, _mm256_set1_epi32(static_cast<int>(PLANE))), first);
    }

    /**
     * @return where the colors belong, valid until make_room()
     */
    uint32_t *colors() const { return colors_.get(); }

    const openrast::simd::pixel_rect_t &rect() const { return rect_; }

    /**
     * @return a bit for every pixel of a row that has layers, from the first one of the tile on. afterwards the row has none
     */
    uint64_t take_row(const int32_t y) {
        const uint64_t columns = columns_[y - rect_.min_y];
        columns_[y - rect_.min_y] = 0;
        return columns;
    }

    /**
     * @return how many layers each of the 8 pixels from x, y on has. afterwards it has none, but color(), alpha() and depth() still
     *         give them
     */
    __always_inline __m256i take_counts(const int32_t x, const int32_t y) {
        const size_t pixel = at(x, y);
        const __m256i count = counts(pixel);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(counts_.get() + pixel), _mm_setzero_si128());
        return count;
    }

    __always_inline __m256i color(const int32_t x, const int32_t y, const int n) const {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(colors_.get() + static_cast<size_t>(n) * PLANE + at(x, y)));
    }
    __always_inline __m256 alpha(const int32_t x, const int32_t y, const int n) const {
        return _mm256_loadu_ps(alphas_.get() + static_cast<size_t>(n) * PLANE + at(x, y));
    }

    /**
     * @return how far away layer n is at sample s, infinity where it doesn't cover that
     */
    __always_inline __m256 depth(const int32_t x, const int32_t y, const int n, const int s) const {
        return _mm256_loadu_ps(depths_.get() + depth_plane(s) + static_cast<size_t>(n) * PLANE + at(x, y));
    }

private:
    // like in tile_owners_t a row goes on for 8 pixels beyond the tile. and a few more after the last row, so that the same pixel
    // of different planes doesn't compete for the same place in the cache
    static constexpr size_t ROW = LARGEST_TILE + 8;
    static constexpr size_t PLANE = ROW * LARGEST_TILE + 16;
    static constexpr int FIRST_ROOM = 8;

    __always_inline size_t at(const int32_t x, const int32_t y) const {
        return static_cast<size_t>(y - rect_.min_y) * ROW + static_cast<size_t>(x - rect_.min_x);
    }

    /**
     * @return how many layers 8 pixels have
     */
    __always_inline __m256i counts(const size_t pixel) const { return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(counts_.get() + pixel))); }

    /**
     * @return the first depth of sample s, all layers of a sample lie together
     */
    __always_inline size_t depth_plane(const int s) const { return static_cast<size_t>(s) * static_cast<size_t>(room_) * PLANE; }

    void make_planes(int room, int samples);

    /**
     * @brief leaves out the farthest layer of a pixel that has no room for more, where several are equally far away the first one
     * @param nearest how far away the new one is
     * @return false when that would be the farthest
     */
    template <int S>
    bool leave_out_farthest(const size_t pixel, const float nearest) {
        size_t farthest = 0;
        float depth = -INFINITY;
        for (size_t n = 0; n < static_cast<size_t>(MOST_LAYERS); ++n) {
            float d = INFINITY;
            for (int s = 0; s < S; ++s) d = std::min(d, depths_[depth_plane(s) + n * PLANE + pixel]);
            if (d > depth) {
                farthest = n;
                depth = d;
            }
        }
        if (nearest > depth) return false;
        // the others stay in their order
        const auto close = [&](auto *plane) {
            for (size_t n = farthest; n + 1 < static_cast<size_t>(MOST_LAYERS); ++n) plane[n * PLANE + pixel] = plane[(n + 1) * PLANE + pixel];
        };
        close(colors_.get());
        close(alphas_.get());
        for (int s = 0; s < S; ++s) close(depths_.get() + depth_plane(s));
        counts_[pixel] = MOST_LAYERS - 1;
        return true;
    }

    std::unique_ptr<uint8_t[]> counts_; // how many layers every pixel has
    std::unique_ptr<uint32_t[]> colors_;
    std::unique_ptr<float[]> alphas_;
    std::unique_ptr<float[]> depths_;
    int room_ = 0; // planes there are in each of them
    int samples_ = 0;
    openrast::simd::pixel_rect_t rect_ = {0, 0, -1, -1};
    uint64_t columns_[LARGEST_TILE] = {}; // see take_row()
};

} // namespace openrast::render_detail
