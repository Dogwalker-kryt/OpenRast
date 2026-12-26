#pragma once

/**
 * @file
 * @brief color buffer (FB2) and depth buffer (DB) with their size chosen at runtime, the compile time sized Framebuffer template, clearing and ppm output
 */

#include <stdint.h>
#include <memory.h>
#include <immintrin.h>
#include <cstdio>
#include <algorithm>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include "../always_inline.h"

namespace openrast {

/**
 * @brief defines a pixel with x, y and color all stored as uint32_t
 */
typedef struct pixel_t {
    uint32_t x;
    uint32_t y;
    uint32_t color;
} pixel_t;

/**
 * @brief writes pixels as a binary ppm (P6), a row at a time
 * @return false if the file can't be created or not all of it gets written; a full disk can show only when the file
 *         gets closed
 */
static inline bool write_ppm_pixels(const char *file_name, const uint32_t *pixels, const size_t width, const size_t height) {
    FILE *ppm_file = fopen(file_name, "wb");
    if (!ppm_file) return false;

    bool written = fprintf(ppm_file, "P6\n%zu %zu\n255\n", width, height) > 0;
    std::unique_ptr<unsigned char[]> row(new unsigned char[width * 3]);
    for (size_t y = 0; y < height && written; ++y) {
        for (size_t x = 0; x < width; ++x) {
            const uint32_t pixel = pixels[y * width + x];

            // Assumes pixel format: 0xAARRGGBB
            row[3 * x]     = (pixel >> 16) & 0xff;
            row[3 * x + 1] = (pixel >> 8)  & 0xff;
            row[3 * x + 2] = pixel & 0xff;
        }
        written = fwrite(row.get(), 1, width * 3, ppm_file) == width * 3;
    }

    const bool closed = fclose(ppm_file) == 0;
    return written && closed;
}

/**
 * @brief Framebuffer class for storing pixel data in a 2D array.
 */
template<size_t Width, size_t Height>
class Framebuffer {
private:

    alignas(32) uint32_t pixels_[Width * Height] = {};

public:
    
    uint32_t *data() noexcept {
        return pixels_;
    }

    const uint32_t *data() const noexcept {
        return pixels_;
    }

    size_t height() {
        return Height;
    }

    size_t width() {
        return Width;
    }

    void clear(uint32_t color_) noexcept {
        const __m256i color_vec = _mm256_set1_epi32(static_cast<int>(color_));
        size_t i{0};

        for (; i + 8 <= Width * Height; i += 8) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(&pixels_[i]), color_vec);
        }
        for (; i < Width * Height; ++i) pixels_[i] = color_;
    }

    pixel_t set_pixel(const size_t x_, const size_t y_, const uint32_t color_) noexcept {
        pixels_[y_ * Width + x_] = color_;
        return {static_cast<uint32_t>(x_), static_cast<uint32_t>(y_), color_};
    }

    uint32_t get_pixel_color(const size_t x_, const size_t y_) noexcept {
        return pixels_[y_ * Width + x_];
    }

    pixel_t get_pixel(const size_t x_, const size_t y_) const noexcept {
        return {static_cast<uint32_t>(x_), static_cast<uint32_t>(y_), pixels_[y_ * Width + x_]};
    }

    bool write_ppm(const char *file_name) {
        return write_ppm_pixels(file_name, pixels_, Width, Height);
    }
};

typedef struct FB2 {
    uint32_t width;
    uint32_t height;
    uint32_t *buffer;

} FB2;

static inline FB2 *create_FB2(const size_t width, const size_t height) {
    if (width > std::numeric_limits<uint32_t>::max() ||
        height > std::numeric_limits<uint32_t>::max() ||
        (height != 0 && width > std::numeric_limits<size_t>::max() / height) ||
        width * height > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        throw std::length_error("Framebuffer dimensions are too large");
    }

    const size_t pixel_count = width * height;
    std::unique_ptr<FB2> fb(new FB2{});
    fb->height = static_cast<uint32_t>(height);
    fb->width = static_cast<uint32_t>(width);
    fb->buffer = static_cast<uint32_t*>(
        ::operator new(pixel_count * sizeof(uint32_t), std::align_val_t{32}));
    for (size_t i = 0; i < pixel_count; ++i) {
        ::new (static_cast<void*>(fb->buffer + i)) uint32_t{0};
    }
    return fb.release();
}

__always_inline void destroy_FB2(FB2 *fb) {
    if (fb) {
        ::operator delete(fb->buffer, std::align_val_t{32});
    }
    delete fb;
}

__always_inline void clear_buf_FB2(FB2 *fb, uint32_t color_) noexcept {
    const size_t total_pixels = static_cast<size_t>(fb->width) * fb->height;
    const __m256i color_vec = _mm256_set1_epi32(static_cast<int>(color_));
    size_t i{0};

    for (; i + 8 <= total_pixels; i += 8) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(&fb->buffer[i]), color_vec);
    }
    for (; i < total_pixels; ++i) fb->buffer[i] = color_;
}

static inline bool write_ppm_FB2(FB2 *fb, const char *file_name) {
    return write_ppm_pixels(file_name, fb->buffer, fb->width, fb->height);
}

__always_inline void set_pixel_FB2(FB2 *fb, const uint32_t x_, const uint32_t y_, const uint32_t color_) {
    fb->buffer[static_cast<size_t>(y_) * fb->width + x_] = color_;
}

__always_inline void set_pixel_pointer_FB2(uint32_t *pixel, const uint32_t color) {
    *pixel = color;
}

__always_inline uint32_t get_pixel_color_FB2(FB2 *fb, const uint32_t x_, const uint32_t y_) {
    return fb->buffer[static_cast<size_t>(y_) * fb->width + x_];
}

__always_inline pixel_t get_pixel_FB2(FB2 *fb, const uint32_t x_, const uint32_t y_) {
    return {x_, y_, fb->buffer[static_cast<size_t>(y_) * fb->width + x_]};
}


typedef struct DB {
    uint32_t width;
    uint32_t height;
    float *buffer;

} DB;

/**
 * @brief depth values are NDC z after the perspective divide, smaller = closer
 */
static inline DB *create_DB(const uint32_t width, const uint32_t height) {
    const size_t pixel_count = static_cast<size_t>(width) * height;
    std::unique_ptr<DB> db(new DB{});

    db->height = height;
    db->width = width;
    db->buffer = new float[pixel_count];
    std::fill(db->buffer, db->buffer + pixel_count, std::numeric_limits<float>::infinity());

    return db.release();
}

__always_inline void destroy_DB(DB *db) {
    if (db) delete[] db->buffer;
    delete db;
}

/**
 * @brief resets every depth value, use infinity so the first triangle always passes
 */
__always_inline void clear_DB(DB *db, const float depth) noexcept {
    const size_t total_pixels = static_cast<size_t>(db->width) * db->height;
    const __m256 depth_vec = _mm256_set1_ps(depth);
    size_t i{0};

    for (; i + 8 <= total_pixels; i += 8) {
        _mm256_storeu_ps(&db->buffer[i], depth_vec);
    }
    for (; i < total_pixels; ++i) db->buffer[i] = depth;
}


};