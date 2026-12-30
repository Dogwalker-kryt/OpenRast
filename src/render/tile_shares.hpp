#pragma once

/**
 * @file
 * @brief which thread draws which tiles: the same ones as in the frame before, as far as the work allows it
 * @note internal to the renderer, not installed
 */

#include <cstddef>
#include <cstdint>
#include <vector>

namespace openrast::render_detail {

/**
 * @brief tiles side by side that are drawn in one go: a single one with triangles, or some without, which only get cleared
 */
struct tile_run_t {
    uint32_t tile; // the first one
    uint32_t count;
    bool triangles;
};

/**
 * @brief gives every thread a part of the picture, tiles that follow each other row by row. a part only changes as much as the
 *        work does, so most of what a thread writes to is still in its own cache from the frame before. a pixel another core
 *        has written to takes longer to get from there than to clear, and in a picture of a simple model there is little more
 *        to do for most of them
 * @note the parts needn't be exact, a thread that is done helps the others: see thread_pool_t::parallel_shares()
 */
class tile_shares_t {
public:
    /**
     * @brief forgets everything when the tiles or the threads aren't those of the last call
     * @param tiles_x tiles in a row
     */
    void resize(size_t tiles, size_t tiles_x, unsigned threads);

    /**
     * @brief finds out what there is to draw, and who does it
     * @param used the tiles with triangles in any order, gets sorted
     * @param triangles how many there are in every tile
     * @param clear all tiles have to be cleared. that is how a frame begins, and when the parts change: every thread gets as many
     *        tiles as took the same time in the frame before, all calls of it together
     */
    void plan(std::vector<uint32_t> *used, const std::vector<uint32_t> &triangles, bool clear);

    /**
     * @return what there is to draw, thread after thread
     */
    const std::vector<tile_run_t> &runs() const { return runs_; }

    /**
     * @return where the runs of a thread begin, or with the number of threads where the last ones end
     */
    size_t first_run(const unsigned thread) const { return first_run_[thread]; }

    /**
     * @brief says how long it took to draw a run, in any unit. all threads can do that at the same time for runs of their own
     */
    void took(const tile_run_t &run, uint64_t time);

private:
    void share();

    size_t tiles_x_ = 0;
    std::vector<float> time_;       // how long every tile took since the last clear, or before a plan how long it is thought to take
    bool timed_ = false;            // a frame has been cleared, so time_ holds one at the next clear
    std::vector<size_t> first_;     // the tiles of thread t are those from first_[t] up to first_[t + 1]
    std::vector<tile_run_t> runs_;
    std::vector<size_t> first_run_; // the same for the runs
};

} // namespace openrast::render_detail
