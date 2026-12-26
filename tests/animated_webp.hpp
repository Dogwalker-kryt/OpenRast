#pragma once

/**
 * @file
 * @brief takes webps apart, to look at what webp_encode() and webp_animation_t write
 */

#include "../src/image/image.hpp"
#include "animated_png.hpp"
#include <cstdint>
#include <string>
#include <vector>

struct webp_chunk_t {
    std::string name;
    std::vector<uint8_t> data;
};

/**
 * @brief number with some bytes, the lowest first
 */
inline uint32_t webp_number(const std::vector<uint8_t> &bytes, const size_t at, const int count) {
    uint32_t v = 0;
    for (int i = 0; i < count; ++i) v |= static_cast<uint32_t>(bytes[at + static_cast<size_t>(i)]) << 8 * i;
    return v;
}

/**
 * @brief the chunks of a file or of a frame. every one begins at an even place, and a byte that is there only for that is 0
 * @param at where the first one begins
 */
inline bool webp_chunks(const std::vector<uint8_t> &bytes, size_t at, std::vector<webp_chunk_t> *out, std::string *why) {
    out->clear();
    while (at < bytes.size()) {
        const size_t left = bytes.size() - at;
        const size_t size = left < 8 ? 0 : webp_number(bytes, at + 4, 4);
        if (left < 8 || size + size % 2 > left - 8) {
            *why = "a chunk runs past the end";
            return false;
        }
        const auto body = bytes.begin() + static_cast<long>(at + 8);
        out->push_back({std::string(bytes.begin() + static_cast<long>(at), bytes.begin() + static_cast<long>(at + 4)), {body, body + static_cast<long>(size)}});
        if (size % 2 != 0 && bytes[at + 8 + size] != 0) {
            *why = "something after " + out->back().name;
            return false;
        }
        at += 8 + size + size % 2;
    }
    return true;
}

/**
 * @brief the chunks of a whole file
 */
inline bool webp_file_chunks(const std::vector<uint8_t> &webp, std::vector<webp_chunk_t> *out, std::string *why) {
    if (webp.size() < 12 || std::string(webp.begin(), webp.begin() + 4) != "RIFF" || std::string(webp.begin() + 8, webp.begin() + 12) != "WEBP") {
        *why = "no webp signature";
        return false;
    }
    if (webp_number(webp, 4, 4) != webp.size() - 8) {
        *why = "the file has another size than it says";
        return false;
    }
    return webp_chunks(webp, 12, out, why);
}

inline std::vector<uint8_t> webp_file_of(const std::vector<webp_chunk_t> &chunks) {
    std::vector<uint8_t> out = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P'};
    const auto number = [&out](const size_t at, const size_t v) {
        for (size_t i = 0; i < 4; ++i) out[at + i] = static_cast<uint8_t>(v >> 8 * i);
    };
    for (const webp_chunk_t &chunk : chunks) {
        out.insert(out.end(), chunk.name.begin(), chunk.name.end());
        out.insert(out.end(), 4, 0);
        number(out.size() - 4, chunk.data.size());
        out.insert(out.end(), chunk.data.begin(), chunk.data.end());
        if (chunk.data.size() % 2 != 0) out.push_back(0);
    }
    number(4, out.size() - 8);
    return out;
}

struct animated_webp_t {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t plays = 1; // 0 = on and on
    bool alpha = false; // says that it has some
    std::vector<shown_frame_t> frames;
    std::vector<uint32_t> durations;     // of the frames, in milliseconds
    std::vector<std::string> kinds; // of the chunks in a frame, "ALPH+VP8 " for example
};

/**
 * @brief reads all frames, and is as strict about how the chunks belong together as the specification
 * @return false when something isn't as it has to be, the reason is in why
 */
inline bool animated_webp_read(const std::vector<uint8_t> &webp, animated_webp_t *out, std::string *why) {
    const auto fail = [why](const std::string &reason) {
        *why = reason;
        return false;
    };
    *out = {};
    std::vector<webp_chunk_t> chunks;
    if (!webp_file_chunks(webp, &chunks, why)) return false;
    if (chunks.size() < 3 || chunks[0].name != "VP8X" || chunks[1].name != "ANIM") return fail("an animation begins with VP8X and ANIM");
    const std::vector<uint8_t> &features = chunks[0].data, &control = chunks[1].data;
    if (features.size() != 10 || control.size() != 6) return fail("VP8X or ANIM has the wrong size");
    const uint32_t flags = webp_number(features, 0, 4);
    if ((flags & ~0x10u) != 0x02) return fail("VP8X says something else than an animation");
    out->alpha = (flags & 0x10) != 0;
    out->width = webp_number(features, 4, 3) + 1;
    out->height = webp_number(features, 7, 3) + 1;
    out->plays = webp_number(control, 4, 2);
    for (size_t i = 2; i < chunks.size(); ++i) {
        const std::vector<uint8_t> &data = chunks[i].data;
        if (chunks[i].name != "ANMF" || data.size() < 16) return fail("something that isn't a frame");
        shown_frame_t frame;
        frame.x = 2 * webp_number(data, 0, 3);
        frame.y = 2 * webp_number(data, 3, 3);
        frame.width = webp_number(data, 6, 3) + 1;
        frame.height = webp_number(data, 9, 3) + 1;
        if (frame.x + frame.width > out->width || frame.y + frame.height > out->height) return fail("a frame is outside of the picture");
        if (i == 2 && (frame.width != out->width || frame.height != out->height)) return fail("the first frame isn't everything");
        if (data[15] != 2) return fail("frames don't just replace what is there");
        out->durations.push_back(webp_number(data, 12, 3));

        // what is in a frame is a picture of its own with a header
        std::vector<webp_chunk_t> parts;
        if (!webp_chunks(data, 16, &parts, why)) return false;
        std::string kind;
        for (const webp_chunk_t &part : parts) kind += (kind.empty() ? "" : "+") + part.name;
        if (kind != "VP8 " && kind != "VP8L" && kind != "ALPH+VP8 ") return fail("a frame with " + kind);
        out->kinds.push_back(kind);
        frame.chunks = static_cast<uint32_t>(parts.size());
        if (kind == "ALPH+VP8 ") {
            webp_chunk_t alone{"VP8X", std::vector<uint8_t>(10)};
            alone.data[0] = 0x10;
            for (size_t b = 0; b < 3; ++b) {
                alone.data[4 + b] = static_cast<uint8_t>((frame.width - 1) >> 8 * b);
                alone.data[7 + b] = static_cast<uint8_t>((frame.height - 1) >> 8 * b);
            }
            parts.insert(parts.begin(), alone);
        }
        const std::vector<uint8_t> alone = webp_file_of(parts);
        image_t part;
        if (!webp_decode(alone.data(), alone.size(), &part, why)) return false;
        if (part.width != frame.width || part.height != frame.height) return fail("a frame has another size than it says");
        for (const uint32_t p : part.pixels) {
            if (p >> 24 != 0xFF && !out->alpha) return fail("alpha that VP8X doesn't know about");
        }
        // what isn't in this part stays as it was
        frame.pixels = out->frames.empty() ? std::vector<uint32_t>(size_t{out->width} * out->height) : out->frames.back().pixels;
        for (uint32_t y = 0; y < frame.height; ++y) {
            for (uint32_t x = 0; x < frame.width; ++x) frame.pixels[size_t{frame.y + y} * out->width + frame.x + x] = part.pixels[size_t{y} * frame.width + x];
        }
        out->frames.push_back(std::move(frame));
    }
    return true;
}
