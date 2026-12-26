/**
 * @file
 * @brief tga and pnm decoders, picking the decoder for a file and reading image files
 */

#include "image.hpp"
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

namespace openrast {

namespace {

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

bool size_ok(const uint64_t width, const uint64_t height) {
    return width > 0 && height > 0 && width <= IMAGE_MAX_SIDE && height <= IMAGE_MAX_SIDE && width * height <= IMAGE_MAX_PIXELS;
}

uint32_t argb(const uint32_t a, const uint32_t r, const uint32_t g, const uint32_t b) {
    return (a << 24) | (r << 16) | (g << 8) | b;
}

bool ends_with_tga(const char *name) {
    if (!name) return false;
    const size_t length = std::strlen(name);
    if (length < 4) return false;
    const char *ext = name + length - 4;
    return ext[0] == '.' && std::tolower(static_cast<unsigned char>(ext[1])) == 't' &&
           std::tolower(static_cast<unsigned char>(ext[2])) == 'g' && std::tolower(static_cast<unsigned char>(ext[3])) == 'a';
}

// ---- tga ----

/**
 * @brief one pixel or color map entry in the stored byte order (b g r a) to ARGB
 * @param alpha_bits from the image descriptor, many files store 32 bit pixels with a meaningless 0 alpha and say so here
 */
uint32_t tga_color(const uint8_t *p, const int bytes, const int alpha_bits, const bool gray) {
    if (gray) {
        const uint32_t a = bytes == 2 && alpha_bits > 0 ? p[1] : 255;
        return argb(a, p[0], p[0], p[0]);
    }
    switch (bytes) {
        case 2: {
            // a1 r5 g5 b5, little endian
            const uint32_t v = p[0] | (p[1] << 8);
            const auto expand = [](const uint32_t c) { return (c << 3) | (c >> 2); };
            const uint32_t a = alpha_bits > 0 ? ((v >> 15) ? 255 : 0) : 255;
            return argb(a, expand((v >> 10) & 31), expand((v >> 5) & 31), expand(v & 31));
        }
        case 3:
            return argb(255, p[2], p[1], p[0]);
        default:
            return argb(alpha_bits > 0 ? p[3] : 255, p[2], p[1], p[0]);
    }
}

} // namespace

bool tga_decode(const uint8_t *data, const size_t size, image_t *out, std::string *error) try {
    if (size < 18) return fail(error, "truncated tga file");

    const uint8_t id_length = data[0];
    const uint8_t map_type = data[1];
    const uint8_t image_type = data[2];
    const uint32_t map_first = data[3] | (data[4] << 8);
    const uint32_t map_length = data[5] | (data[6] << 8);
    const uint32_t map_bits = data[7];
    const uint32_t width = data[12] | (data[13] << 8);
    const uint32_t height = data[14] | (data[15] << 8);
    const uint32_t pixel_bits = data[16];
    const uint8_t descriptor = data[17];
    const int alpha_bits = descriptor & 15;
    const bool top_down = descriptor & 0x20;
    const bool right_to_left = descriptor & 0x10;

    const bool rle = image_type >= 9;
    const uint8_t base_type = rle ? image_type - 8 : image_type;
    if (map_type > 1 || (base_type != 1 && base_type != 2 && base_type != 3)) return fail(error, "unsupported tga image type");
    if (!size_ok(width, height)) return fail(error, "tga image is empty or too big");

    const bool mapped = base_type == 1;
    const bool gray = base_type == 3;
    if (mapped && (map_type != 1 || pixel_bits != 8)) return fail(error, "unsupported tga color map");
    if (gray && pixel_bits != 8 && pixel_bits != 16) return fail(error, "unsupported tga gray depth");
    if (base_type == 2 && pixel_bits != 16 && pixel_bits != 24 && pixel_bits != 32) return fail(error, "unsupported tga pixel depth");

    size_t at = 18 + static_cast<size_t>(id_length);

    // color map entries, only kept for mapped images, the others just skip it
    std::vector<uint32_t> map;
    if (map_type == 1) {
        const int entry_bytes = static_cast<int>((map_bits + 7) / 8);
        if (entry_bytes < 2 || entry_bytes > 4) return fail(error, "unsupported tga color map depth");
        const size_t map_size = static_cast<size_t>(map_length) * entry_bytes;
        if (at > size || size - at < map_size) return fail(error, "truncated tga file");
        if (mapped) {
            map.resize(map_first + map_length);
            for (uint32_t i = 0; i < map_length; ++i) map[map_first + i] = tga_color(data + at + i * entry_bytes, entry_bytes, alpha_bits, false);
        }
        at += map_size;
    }

    const int bytes = static_cast<int>(pixel_bits / 8);
    const size_t count = static_cast<size_t>(width) * height;
    std::vector<uint32_t> pixels(count);

    const auto decode_pixel = [&](const uint8_t *p, uint32_t *color) {
        if (!mapped) {
            *color = tga_color(p, bytes, alpha_bits, gray);
            return true;
        }
        if (p[0] >= map.size()) return false;
        *color = map[p[0]];
        return true;
    };

    // pixels in file order, flipped into place below
    size_t done = 0;
    while (done < count) {
        if (!rle) {
            if (at > size || (size - at) / bytes < count) return fail(error, "truncated tga file");
            for (; done < count; ++done, at += bytes) {
                if (!decode_pixel(data + at, &pixels[done])) return fail(error, "tga color map index out of range");
            }
            break;
        }

        if (at >= size) return fail(error, "truncated tga file");
        const uint8_t packet = data[at++];
        const size_t run = (packet & 0x7F) + 1u;
        if (run > count - done) return fail(error, "tga run goes past the end of the image");

        if (packet & 0x80) {
            if (size - at < static_cast<size_t>(bytes)) return fail(error, "truncated tga file");
            uint32_t color;
            if (!decode_pixel(data + at, &color)) return fail(error, "tga color map index out of range");
            at += bytes;
            for (size_t i = 0; i < run; ++i) pixels[done++] = color;
        } else {
            if ((size - at) / bytes < run) return fail(error, "truncated tga file");
            for (size_t i = 0; i < run; ++i, at += bytes) {
                if (!decode_pixel(data + at, &pixels[done++])) return fail(error, "tga color map index out of range");
            }
        }
    }

    image_t image;
    image.width = width;
    image.height = height;
    image.pixels.resize(count);
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t src_y = top_down ? y : height - 1 - y;
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t src_x = right_to_left ? width - 1 - x : x;
            image.pixels[static_cast<size_t>(y) * width + x] = pixels[static_cast<size_t>(src_y) * width + src_x];
        }
    }

    *out = std::move(image);
    return true;

} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while decoding tga");
}

// ---- pnm ----

namespace {

struct pnm_reader_t {
    const uint8_t *p;
    const uint8_t *end;

    void skip_space_and_comments() {
        while (p < end) {
            if (*p == '#') {
                while (p < end && *p != '\n') ++p;
            } else if (std::isspace(*p)) {
                ++p;
            } else {
                break;
            }
        }
    }

    bool number(uint32_t *out) {
        skip_space_and_comments();
        if (p >= end || !std::isdigit(*p)) return false;
        uint64_t value = 0;
        while (p < end && std::isdigit(*p)) {
            value = value * 10 + static_cast<uint64_t>(*p++ - '0');
            if (value > 0xFFFFFFFFu) return false;
        }
        *out = static_cast<uint32_t>(value);
        return true;
    }
};

} // namespace

bool pnm_decode(const uint8_t *data, const size_t size, image_t *out, std::string *error) try {
    if (size < 3 || data[0] != 'P') return fail(error, "not a pnm file");
    const char kind = static_cast<char>(data[1]);
    if (kind != '2' && kind != '3' && kind != '5' && kind != '6') return fail(error, "unsupported pnm type, only P2, P3, P5 and P6");

    const bool color = kind == '3' || kind == '6';
    const bool binary = kind == '5' || kind == '6';
    pnm_reader_t r{data + 2, data + size};

    uint32_t width, height, maxval;
    if (!r.number(&width) || !r.number(&height) || !r.number(&maxval)) return fail(error, "bad pnm header");
    if (!size_ok(width, height)) return fail(error, "pnm image is empty or too big");
    if (maxval == 0 || maxval > 65535) return fail(error, "bad pnm maxval");

    // exactly one whitespace byte separates the header from binary data
    if (binary) {
        if (r.p >= r.end || !std::isspace(*r.p)) return fail(error, "bad pnm header");
        ++r.p;
    }

    const uint32_t channels = color ? 3 : 1;
    const size_t count = static_cast<size_t>(width) * height;
    const uint32_t sample_bytes = maxval > 255 ? 2 : 1;
    if (binary && static_cast<size_t>(r.end - r.p) / (channels * sample_bytes) < count) return fail(error, "truncated pnm file");

    const auto next_sample = [&](uint32_t *value) {
        if (!binary) return r.number(value) && *value <= maxval;
        *value = sample_bytes == 2 ? static_cast<uint32_t>((r.p[0] << 8) | r.p[1]) : r.p[0];
        r.p += sample_bytes;
        return *value <= maxval;
    };

    image_t image;
    image.width = width;
    image.height = height;
    image.pixels.resize(count);
    for (size_t i = 0; i < count; ++i) {
        uint32_t v[3];
        for (uint32_t c = 0; c < channels; ++c) {
            if (!next_sample(&v[c])) return fail(error, "bad or missing pnm sample");
            v[c] = (v[c] * 255 + maxval / 2) / maxval;
        }
        image.pixels[i] = color ? argb(255, v[0], v[1], v[2]) : argb(255, v[0], v[0], v[0]);
    }

    *out = std::move(image);
    return true;

} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while decoding pnm");
}

// ---- format detection and files ----

bool image_decode(const uint8_t *data, const size_t size, const char *name, image_t *out, std::string *error) {
    if (size >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') return png_decode(data, size, out, error);
    if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) return jpeg_decode(data, size, out, error);
    if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) return webp_decode(data, size, out, error);
    if (size >= 2 && data[0] == 'P' && data[1] >= '1' && data[1] <= '7') return pnm_decode(data, size, out, error);
    if (ends_with_tga(name)) return tga_decode(data, size, out, error);
    return fail(error, "unknown image format, supported are png, jpeg, webp, tga and pnm");
}

namespace {

bool read_all(const char *path, std::vector<uint8_t> *bytes, std::string *error) {
    // closed also when memory runs out
    struct closer_t {
        void operator()(FILE *file) const { std::fclose(file); }
    };
    std::unique_ptr<FILE, closer_t> file(std::fopen(path, "rb"));
    if (!file) {
        if (error) *error = std::strerror(errno);
        return false;
    }

    uint8_t buffer[1 << 16];
    size_t n;
    while ((n = std::fread(buffer, 1, sizeof(buffer), file.get())) > 0) bytes->insert(bytes->end(), buffer, buffer + n);
    return std::ferror(file.get()) ? fail(error, "read error") : true;
}

} // namespace

bool image_load(const char *path, image_t *out, std::string *error) try {
    std::vector<uint8_t> bytes;
    return read_all(path, &bytes, error) && image_decode(bytes.data(), bytes.size(), path, out, error);
} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while reading the image");
}

bool hdr_load(const char *path, hdr_image_t *out, std::string *error) try {
    std::vector<uint8_t> bytes;
    return read_all(path, &bytes, error) && hdr_decode(bytes.data(), bytes.size(), out, error);
} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while reading the picture");
}

} // namespace openrast
