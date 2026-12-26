#pragma once

/**
 * @file
 * @brief takes animated pngs apart, to look at what png_animation_t writes
 */

#include "../src/image/deflate.hpp"
#include "../src/image/image.hpp"
#include "test_common.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

/**
 * @brief a frame as a browser shows it, and the part of it that is in the file
 */
struct shown_frame_t {
    std::vector<uint32_t> pixels; // of the whole picture
    uint32_t x = 0, y = 0, width = 0, height = 0;
    uint32_t chunks = 0; // of its data
};

struct animated_png_t {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t plays = 1;             // 0 = on and on
    uint32_t frames_per_second = 0; // the same for all frames, as the denominator of 1 / it
    std::vector<shown_frame_t> frames;
};

inline std::vector<uint8_t> bytes_of(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/**
 * @brief reads all frames, and is as strict about how the chunks belong together as the specification
 * @return false when something isn't as it has to be, the reason is in why
 */
inline bool animated_png_read(const std::vector<uint8_t> &png, animated_png_t *out, std::string *why) {
    const auto u32 = [&png](const size_t at) {
        return static_cast<uint32_t>(png[at]) << 24 | static_cast<uint32_t>(png[at + 1]) << 16 | static_cast<uint32_t>(png[at + 2]) << 8 | png[at + 3];
    };
    const auto fail = [why](const std::string &reason) {
        *why = reason;
        return false;
    };
    const auto add_u32 = [](std::vector<uint8_t> *bytes, const uint32_t v) {
        for (int shift = 24; shift >= 0; shift -= 8) bytes->push_back(static_cast<uint8_t>(v >> shift));
    };
    const auto add_chunk = [&add_u32](std::vector<uint8_t> *bytes, const char *type, const std::vector<uint8_t> &data) {
        add_u32(bytes, static_cast<uint32_t>(data.size()));
        const size_t from = bytes->size();
        bytes->insert(bytes->end(), type, type + 4);
        bytes->insert(bytes->end(), data.begin(), data.end());
        add_u32(bytes, crc32(bytes->data() + from, bytes->size() - from));
    };

    *out = {};
    const std::vector<uint8_t> signature = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (png.size() < 8 || std::memcmp(png.data(), signature.data(), 8) != 0) return fail("no png signature");
    std::vector<uint8_t> header, data; // of the picture, and of the frame that is read
    uint32_t said = 0, sequence = 0;
    bool ended = false;
    // a frame is a png of its own when the chunks have other names
    const auto finish_frame = [&]() {
        shown_frame_t &frame = out->frames.back();
        if (data.empty()) return fail("a frame without data");
        std::vector<uint8_t> size, alone = signature;
        add_u32(&size, frame.width);
        add_u32(&size, frame.height);
        std::copy(size.begin(), size.end(), header.begin());
        add_chunk(&alone, "IHDR", header);
        add_chunk(&alone, "IDAT", data);
        add_chunk(&alone, "IEND", {});
        image_t part;
        if (!png_decode(alone.data(), alone.size(), &part, why)) return false;
        // what isn't in this part stays as it was
        frame.pixels = out->frames.size() > 1 ? out->frames[out->frames.size() - 2].pixels : std::vector<uint32_t>(size_t{out->width} * out->height);
        for (uint32_t y = 0; y < frame.height; ++y) {
            for (uint32_t x = 0; x < frame.width; ++x) frame.pixels[size_t{frame.y + y} * out->width + frame.x + x] = part.pixels[size_t{y} * frame.width + x];
        }
        data.clear();
        return true;
    };
    std::string before = "nothing";
    for (size_t at = 8; at < png.size();) {
        if (ended) return fail("something after IEND");
        if (png.size() - at < 12 || u32(at) > png.size() - at - 12) return fail("a chunk runs past the end");
        const size_t length = u32(at), body = at + 8;
        const std::string type(reinterpret_cast<const char *>(png.data() + at + 4), 4);
        if (crc32(png.data() + at + 4, length + 4) != u32(body + length)) return fail(type + " has a wrong crc");
        if ((type == "IHDR") != (before == "nothing") || (type == "acTL") != (before == "IHDR")) return fail(type + " after " + before);
        if (type == "IHDR") {
            header.assign(png.begin() + static_cast<long>(body), png.begin() + static_cast<long>(body + length));
            if (length != 13) return fail("IHDR has the wrong size");
            out->width = u32(body);
            out->height = u32(body + 4);
        } else if (type == "acTL") {
            if (length != 8) return fail("acTL has the wrong size");
            said = u32(body);
            out->plays = u32(body + 4);
        } else if (type == "fcTL") {
            if (length != 26) return fail("fcTL has the wrong size");
            if (!out->frames.empty() && !finish_frame()) return false;
            if (u32(body) != sequence++) return fail("fcTL has the wrong number");
            shown_frame_t frame;
            frame.width = u32(body + 4);
            frame.height = u32(body + 8);
            frame.x = u32(body + 12);
            frame.y = u32(body + 16);
            const bool fits = frame.width > 0 && frame.height > 0 && frame.x + frame.width <= out->width && frame.y + frame.height <= out->height;
            if (!fits || (out->frames.empty() && (frame.width != out->width || frame.height != out->height))) return fail("a frame has the wrong size");
            const uint32_t numerator = u32(body + 20) >> 16, denominator = u32(body + 20) & 0xFFFF;
            if (numerator != 1 || (!out->frames.empty() && denominator != out->frames_per_second)) return fail("a frame has the wrong duration");
            out->frames_per_second = denominator;
            if (png[body + 24] != 0 || png[body + 25] != 0) return fail("frames don't just replace what is there");
            out->frames.push_back(frame);
        } else if (type == "IDAT" || type == "fdAT") {
            // the first frame is the picture other programs see
            if (out->frames.empty() || (type == "IDAT") != (out->frames.size() == 1)) return fail(type + " in the wrong place");
            const size_t skip = type == "fdAT" ? 4 : 0;
            if (length <= skip || (skip != 0 && u32(body) != sequence++)) return fail(type + " has the wrong number or no data");
            data.insert(data.end(), png.begin() + static_cast<long>(body + skip), png.begin() + static_cast<long>(body + length));
            ++out->frames.back().chunks;
        } else if (type == "IEND") {
            if (length != 0) return fail("IEND has data");
            if (out->frames.empty() || !finish_frame()) return false;
            ended = true;
        } else {
            return fail("unexpected " + type);
        }
        before = type;
        at = body + length + 4;
    }
    if (!ended) return fail("no IEND");
    if (said != out->frames.size()) return fail("acTL says " + std::to_string(said) + " frames, there are " + std::to_string(out->frames.size()));
    return true;
}
