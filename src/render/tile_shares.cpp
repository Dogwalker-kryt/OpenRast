/**
 * @file
 * @brief shares the tiles of a picture among the threads
 */

#include "tile_shares.hpp"
#include <algorithm>

namespace openrast::render_detail {

namespace {

// clearing a tile takes about as long as this many triangles, for pictures without a frame before them
constexpr float CLEAR_TIME = 32.0f;

} // namespace

void tile_shares_t::resize(const size_t tiles, const size_t tiles_x, const unsigned threads) {
    if (time_.size() == tiles && tiles_x_ == tiles_x && first_.size() == size_t{threads} + 1) return;
    tiles_x_ = tiles_x;
    time_.assign(tiles, 0.0f);
    timed_ = false;
    first_.assign(size_t{threads} + 1, 0);
    first_run_.assign(size_t{threads} + 1, 0);
}

void tile_shares_t::share() {
    double total = 0.0;
    for (const float time : time_) total += time;
    const size_t threads = first_.size() - 1;
    size_t tile = 0;
    double sum = 0.0; // of the tiles before tile
    for (size_t t = 0; t < threads; ++t) {
        const double begin = total * static_cast<double>(t) / static_cast<double>(threads);
        // a tile belongs to the thread that has its middle
        while (tile < time_.size() && sum + 0.5 * time_[tile] < begin) sum += time_[tile++];
        first_[t] = tile;
    }
    first_[0] = 0;
    first_[threads] = time_.size();
}

void tile_shares_t::plan(std::vector<uint32_t> *used, const std::vector<uint32_t> &triangles, const bool clear) {
    if (clear || !timed_) {
        if (!timed_) {
            // no frame before this one, or nobody ever clears
            for (size_t i = 0; i < time_.size(); ++i) time_[i] = static_cast<float>(triangles[i]) + (clear ? CLEAR_TIME : 0.0f);
        }
        share();
        std::fill(time_.begin(), time_.end(), 0.0f);
        timed_ = clear;
    }

    const size_t threads = first_.size() - 1;
    runs_.clear();
    if (!clear) {
        // the heaviest ones first. there may be only a few, and no thread should begin a big one when the others are nearly done
        std::sort(used->begin(), used->end());
        size_t next = 0;
        for (size_t t = 0; t < threads; ++t) {
            first_run_[t] = next;
            for (; next < used->size() && (*used)[next] < first_[t + 1]; ++next) runs_.push_back({(*used)[next], 1, true});
            std::sort(runs_.begin() + static_cast<ptrdiff_t>(first_run_[t]), runs_.end(), [&](const tile_run_t &a, const tile_run_t &b) {
                return triangles[a.tile] != triangles[b.tile] ? triangles[a.tile] > triangles[b.tile] : a.tile < b.tile;
            });
        }
    } else {
        for (size_t t = 0; t < threads; ++t) {
            first_run_[t] = runs_.size();
            for (size_t tile = first_[t]; tile < first_[t + 1]; ++tile) {
                const bool filled = triangles[tile] > 0;
                if (!filled && runs_.size() > first_run_[t] && !runs_.back().triangles && tile % tiles_x_ != 0) {
                    ++runs_.back().count;
                } else {
                    runs_.push_back({static_cast<uint32_t>(tile), 1, filled});
                }
            }
        }
    }
    first_run_[threads] = runs_.size();
}

void tile_shares_t::took(const tile_run_t &run, const uint64_t time) {
    const float each = static_cast<float>(time) / static_cast<float>(run.count);
    for (uint32_t i = 0; i < run.count; ++i) time_[run.tile + i] += each;
}

} // namespace openrast::render_detail
