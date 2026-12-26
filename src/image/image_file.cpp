/**
 * @file
 * @brief puts pictures into files: whole ones at once, and pictures that move frame by frame. of those only what changed since the
 *        frame before gets compressed, several frames side by side
 */

#include "../render/thread_pool.hpp"
#include "image.hpp"
#include "image_file.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>

namespace openrast {

namespace {

bool fail(std::string *error, const std::string &reason) {
    if (error) *error = reason;
    return false;
}

} // namespace

bool image_file_write(const char *path, const std::vector<uint8_t> &bytes, std::string *error) {
    std::FILE *file = std::fopen(path, "wb");
    if (file == nullptr) return fail(error, std::string("could not create ") + path + ": " + std::strerror(errno));
    const bool written = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
    const bool closed = std::fclose(file) == 0;
    return (written && closed) || fail(error, std::string("could not write ") + path);
}

animated_image_t::~animated_image_t() {
    if (file_) std::fclose(file_);
}

bool animated_image_t::open_file(const char *path, const uint32_t width, const uint32_t height, const uint32_t frames_per_second, const image_alpha_t alpha, std::string *error) {
    if (path == nullptr) return fail(error, std::string("no ") + format_ + " file name");
    if (file_) return fail(error, std::string("the ") + format_ + " before isn't closed");
    file_ = std::fopen(path, "wb");
    if (file_ == nullptr) return fail(error, std::string("could not create ") + path + ": " + std::strerror(errno));
    path_ = path;
    size_ = 0;
    width_ = width;
    height_ = height;
    frames_per_second_ = frames_per_second;
    alpha_ = alpha;
    frames_ = 0;
    threads_ = thread_pool_t::physical_cores();
    waiting_.clear();
    return write(header(), error);
}

bool animated_image_t::write(const std::vector<uint8_t> &bytes, std::string *error) {
    if (file_ == nullptr) return fail(error, std::string("no animated ") + format_ + " is open");
    const bool fits = bytes.size() <= most_bytes_ - size_;
    if (fits && (bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), file_) == bytes.size())) {
        size_ += bytes.size();
        return true;
    }
    // nothing more can come after a hole
    std::fclose(file_);
    file_ = nullptr;
    return fail(error, fits ? "could not write " + path_ : path_ + " gets bigger than a " + format_ + " can be");
}

bool animated_image_t::add(const uint32_t *pixels, std::string *error) try {
    if (file_ == nullptr) return fail(error, std::string("no animated ") + format_ + " is open");
    if (pixels == nullptr) return fail(error, "no pixels to encode");
    waiting_.emplace_back(pixels, pixels + static_cast<size_t>(width_) * height_);
    const size_t written = frames_ > 0 ? 1 : 0;
    return waiting_.size() - written < threads_ || write_waiting(error);

} catch (const std::bad_alloc &) {
    return fail(error, std::string("out of memory while encoding ") + format_);
}

/**
 * @brief the smallest part of a frame that has everything in it that isn't like in the one before
 */
animated_image_t::part_t animated_image_t::find_changes(const std::vector<uint32_t> &before, const std::vector<uint32_t> &now) const {
    const uint32_t counts = alpha_ == IMAGE_WITH_ALPHA ? 0xFFFFFFFFu : 0xFFFFFFu;
    uint32_t left = width_, right = 0, top = height_, bottom = 0;
    for (uint32_t y = 0; y < height_; ++y) {
        const size_t row = static_cast<size_t>(y) * width_;
        const auto same = [&](const uint32_t x) { return ((before[row + x] ^ now[row + x]) & counts) == 0; };
        uint32_t first = 0, last = width_ - 1;
        while (first < width_ && same(first)) ++first;
        if (first == width_) continue;
        while (same(last)) --last;
        left = std::min(left, first);
        right = std::max(right, last);
        top = std::min(top, y);
        bottom = y;
    }
    if (top == height_) return {0, 0, 1, 1}; // it needs at least one pixel
    left -= left % part_step_;
    top -= top % part_step_;
    return {left, top, right - left + 1, bottom - top + 1};
}

bool animated_image_t::write_waiting(std::string *error) {
    const size_t written = frames_ > 0 ? 1 : 0;
    const size_t count = waiting_.size() - written;
    std::vector<part_t> parts(count);
    std::vector<std::vector<uint8_t>> compressed(count);
    parallel_for(count, threads_, [&](const size_t i) {
        const size_t frame = i + written;
        const std::vector<uint32_t> &pixels = waiting_[frame];
        parts[i] = frame > 0 ? find_changes(waiting_[frame - 1], pixels) : part_t{0, 0, width_, height_};
        compressed[i] = compress(pixels.data() + static_cast<size_t>(parts[i].y) * width_ + parts[i].x, parts[i]);
    });
    for (size_t i = 0; i < count; ++i) {
        if (!write(frame(parts[i], compressed[i]), error)) return false;
        ++frames_;
    }
    // the next ones are compared with the last one
    waiting_.erase(waiting_.begin(), waiting_.end() - 1);
    return true;
}

bool animated_image_t::close(std::string *error) try {
    if (file_ == nullptr) return fail(error, std::string("no animated ") + format_ + " is open");
    if (waiting_.empty()) return fail(error, std::string("an animated ") + format_ + " needs a frame");
    if (!write_waiting(error)) return false;
    waiting_.clear();
    if (!write(end(), error)) return false;
    // now it's known what comes after the header
    const std::vector<uint8_t> first = header();
    const bool finished = std::fseek(file_, 0, SEEK_SET) == 0 && std::fwrite(first.data(), 1, first.size(), file_) == first.size();
    const bool closed = std::fclose(file_) == 0;
    file_ = nullptr;
    return (finished && closed) || fail(error, "could not write " + path_);

} catch (const std::bad_alloc &) {
    return fail(error, std::string("out of memory while encoding ") + format_);
}

} // namespace openrast
