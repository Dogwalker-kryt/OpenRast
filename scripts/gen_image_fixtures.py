#!/usr/bin/env python3
"""
Writes the image decoder test fixtures into tests/data/images/.

Every image comes with <name>.argb: the pixels the decoder has to produce, as little endian uint32 ARGB,
rows from the top. They are computed here from the source values, independently of the C++ decoders.
manifest.txt lists "<file> <width> <height> <max channel difference>" per fixture.

PNGs are encoded with python's zlib, an independent deflate implementation, with every compression
strategy (stored, fixed huffman, dynamic huffman, rle, huffman only), all row filters, adam7 interlacing,
every color type and bit depth and transparency.

JPEGs are encoded and decoded with the system's libjpeg-turbo through scripts/jpeg_fixture_tool.c, which this
script compiles (needs a C compiler and the libjpeg-turbo headers, e.g. libjpeg-turbo8-dev). The expected pixels
are libjpeg-turbo's, the decoder has to match them exactly.

WebP files come from two places: Pillow's libwebp encodes some (pip install pillow), and the others are put together
here bit by bit, with settings and combinations no encoder uses. The expected pixels are always libwebp's.

usage: python3 scripts/gen_image_fixtures.py [out_dir]
"""

import io
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "tests", "data", "images")

ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]

manifest = []


def argb(a, r, g, b):
    return (a << 24) | (r << 16) | (g << 8) | b


def save(name, data, width, height, expected, tolerance=0):
    assert len(expected) == width * height
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(data)
    base = os.path.splitext(name)[0]
    with open(os.path.join(OUT, base + ".argb"), "wb") as f:
        f.write(struct.pack("<%dI" % len(expected), *expected))
    manifest.append("%s %d %d %d" % (name, width, height, tolerance))


# ---- png ----

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def filter_row(kind, cur, prev, bpp):
    out = bytearray(len(cur))
    for i in range(len(cur)):
        left = cur[i - bpp] if i >= bpp else 0
        up = prev[i]
        up_left = prev[i - bpp] if i >= bpp else 0
        if kind == 0:
            p = 0
        elif kind == 1:
            p = left
        elif kind == 2:
            p = up
        elif kind == 3:
            p = (left + up) // 2
        else:
            p = paeth(left, up, up_left)
        out[i] = (cur[i] - p) & 0xFF
    return bytes(out)


def pack_samples(samples, depth):
    """samples of one row, already flattened over the channels"""
    if depth == 8:
        return bytes(samples)
    if depth == 16:
        return b"".join(struct.pack(">H", s) for s in samples)
    out = bytearray()
    acc, bits = 0, 0
    for s in samples:
        acc = (acc << depth) | s
        bits += depth
        if bits == 8:
            out.append(acc)
            acc, bits = 0, 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


def encode_png(width, height, color_type, depth, pixel, interlace=False, level=6, strategy=zlib.Z_DEFAULT_STRATEGY,
               filters=None, palette=None, trns=None, idat_size=None):
    """pixel(x, y) returns the samples of one pixel as a tuple"""
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    bpp = max(1, channels * depth // 8)
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]

    raw = bytearray()
    row_counter = 0
    for x0, y0, dx, dy in passes:
        xs = list(range(x0, width, dx))
        ys = list(range(y0, height, dy))
        if not xs or not ys:
            continue
        prev = bytes(len(pack_samples([0] * (len(xs) * channels), depth)))
        for y in ys:
            samples = []
            for x in xs:
                samples.extend(pixel(x, y))
            cur = pack_samples(samples, depth)
            kind = filters(row_counter) if filters else 0
            row_counter += 1
            raw.append(kind)
            raw.extend(filter_row(kind, cur, prev, bpp))
            prev = cur

    compressor = zlib.compressobj(level, zlib.DEFLATED, 15, 9, strategy)
    compressed = compressor.compress(bytes(raw)) + compressor.flush()

    out = b"\x89PNG\r\n\x1a\n"
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, 1 if interlace else 0))
    out += chunk(b"tEXt", b"Comment\x00ancillary chunks get skipped")
    if palette is not None:
        out += chunk(b"PLTE", b"".join(bytes(c) for c in palette))
    if trns is not None:
        out += chunk(b"tRNS", trns)
    step = idat_size or len(compressed)
    for i in range(0, len(compressed), step):
        out += chunk(b"IDAT", compressed[i:i + step])
    out += chunk(b"IEND", b"")
    return out


def to8(v, depth):
    """16 bit samples get rounded like libpng does, not just cut to their high byte"""
    return {1: v * 255, 2: v * 85, 4: v * 17, 8: v, 16: (v * 255 + 32767) // 65535}[depth]


def png_fixtures():
    W, H = 37, 23

    def red(x, y): return (x * 37 + y * 11) & 255
    def green(x, y): return (x * 7 + y * 53 + 100) & 255
    def blue(x, y): return (x * x + y * 3) & 255
    def alpha(x, y): return (x * 5 + y * 29 + 7) & 255
    def gray(x, y): return (x * 13 + y * 29) & 255
    def low(x, y): return (x * 3 + y) & 255  # low byte of 16 bit samples, the decoder drops it

    every_filter = lambda row: row % 5

    strategies = [
        ("stored", 0, zlib.Z_DEFAULT_STRATEGY),
        ("fixed", 9, zlib.Z_FIXED),
        ("dynamic", 9, zlib.Z_DEFAULT_STRATEGY),
        ("rle", 6, zlib.Z_RLE),
        ("huffonly", 6, zlib.Z_HUFFMAN_ONLY),
    ]

    for interlace in (False, True):
        tag = "i" if interlace else "n"

        # rgb 8 bit, every compression strategy
        for sname, level, strategy in strategies:
            data = encode_png(W, H, 2, 8, lambda x, y: (red(x, y), green(x, y), blue(x, y)), interlace, level, strategy, every_filter)
            save("rgb8_%s_%s.png" % (sname, tag), data, W, H,
                 [argb(255, red(x, y), green(x, y), blue(x, y)) for y in range(H) for x in range(W)])

        # rgba 8 and 16 bit, split into many IDAT chunks
        data = encode_png(W, H, 6, 8, lambda x, y: (red(x, y), green(x, y), blue(x, y), alpha(x, y)), interlace,
                          filters=every_filter, idat_size=97)
        save("rgba8_%s.png" % tag, data, W, H,
             [argb(alpha(x, y), red(x, y), green(x, y), blue(x, y)) for y in range(H) for x in range(W)])

        rgba16 = lambda x, y: ((red(x, y) << 8) | low(x, y), (green(x, y) << 8) | low(y, x),
                               (blue(x, y) << 8) | 255, (alpha(x, y) << 8) | low(x, x))
        data = encode_png(W, H, 6, 16, rgba16, interlace, filters=every_filter)
        save("rgba16_%s.png" % tag, data, W, H,
             [argb(to8(rgba16(x, y)[3], 16), *[to8(v, 16) for v in rgba16(x, y)[:3]]) for y in range(H) for x in range(W)])

        rgb16 = lambda x, y: ((red(x, y) << 8) | 1, (green(x, y) << 8) | 0x80, (blue(x, y) << 8) | 0xFF)
        data = encode_png(W, H, 2, 16, rgb16, interlace, filters=lambda row: 4)
        save("rgb16_%s.png" % tag, data, W, H,
             [argb(255, *[to8(v, 16) for v in rgb16(x, y)]) for y in range(H) for x in range(W)])

        # gray, every depth
        for depth in (1, 2, 4, 8, 16):
            top = (1 << depth) - 1
            if depth == 16:
                sample = lambda x, y: (gray(x, y) << 8) | low(x, y)
            else:
                sample = lambda x, y, top=top: (x * 3 + y * 5 + x * y) % (top + 1)
            data = encode_png(W, H, 0, depth, lambda x, y, s=sample: (s(x, y),), interlace, filters=every_filter)
            save("gray%d_%s.png" % (depth, tag), data, W, H,
                 [argb(255, to8(sample(x, y), depth), to8(sample(x, y), depth), to8(sample(x, y), depth))
                  for y in range(H) for x in range(W)])

        # gray + alpha
        for depth in (8, 16):
            if depth == 8:
                pix = lambda x, y: (gray(x, y), alpha(x, y))
            else:
                pix = lambda x, y: ((gray(x, y) << 8) | 9, (alpha(x, y) << 8) | 200)
            data = encode_png(W, H, 4, depth, pix, interlace, filters=every_filter)
            save("grayalpha%d_%s.png" % (depth, tag), data, W, H,
                 [argb(to8(pix(x, y)[1], depth), *[to8(pix(x, y)[0], depth)] * 3) for y in range(H) for x in range(W)])

        # palette, every depth, with partial tRNS
        for depth in (1, 2, 4, 8):
            count = min(1 << depth, 200)
            palette = [((i * 41) & 255, (i * 97 + 3) & 255, (i * 13 + 50) & 255) for i in range(count)]
            alphas = bytes((i * 61 + 5) & 255 for i in range(min(count, 5)))
            index = lambda x, y, count=count: (x * 3 + y * 5) % count
            data = encode_png(W, H, 3, depth, lambda x, y, index=index: (index(x, y),), interlace,
                              filters=every_filter, palette=palette, trns=alphas)
            expected = []
            for y in range(H):
                for x in range(W):
                    i = index(x, y)
                    a = alphas[i] if i < len(alphas) else 255
                    expected.append(argb(a, *palette[i]))
            save("palette%d_%s.png" % (depth, tag), data, W, H, expected)

        # color keys: one gray value and one rgb value are fully transparent
        key = 77
        data = encode_png(W, H, 0, 8, lambda x, y: (gray(x, y),), interlace, trns=struct.pack(">H", key))
        save("graykey_%s.png" % tag, data, W, H,
             [argb(0 if gray(x, y) == key else 255, gray(x, y), gray(x, y), gray(x, y)) for y in range(H) for x in range(W)])

        rgb_key = (red(3, 4), green(3, 4), blue(3, 4))
        data = encode_png(W, H, 2, 8, lambda x, y: (red(x, y), green(x, y), blue(x, y)), interlace,
                          trns=struct.pack(">HHH", *rgb_key))
        save("rgbkey_%s.png" % tag, data, W, H,
             [argb(0 if (red(x, y), green(x, y), blue(x, y)) == rgb_key else 255, red(x, y), green(x, y), blue(x, y))
              for y in range(H) for x in range(W)])

    # tiny images, some adam7 passes are empty
    for w, h in ((1, 1), (2, 1), (1, 3), (3, 5), (9, 9)):
        for interlace in (False, True):
            data = encode_png(w, h, 2, 8, lambda x, y: (red(x, y), green(x, y), blue(x, y)), interlace, filters=every_filter)
            save("tiny_%dx%d_%s.png" % (w, h, "i" if interlace else "n"), data, w, h,
                 [argb(255, red(x, y), green(x, y), blue(x, y)) for y in range(h) for x in range(w)])

    # bigger with long repeats: long matches and distances up to the 32 KiB window
    BW, BH = 256, 128
    def big(x, y):
        block = ((x // 40) + (y // 30)) % 3
        return (((x * 7) & 255) if block == 0 else 128, (y * 3) & 255 if block != 2 else 64, (x ^ y) & 255)
    data = encode_png(BW, BH, 2, 8, big, False, 9, filters=lambda row: (row // 7) % 5)
    save("big_rgb.png", data, BW, BH, [argb(255, *big(x, y)) for y in range(BH) for x in range(BW)])


# ---- tga ----

def tga_fixtures():
    W, H = 29, 17

    def color(x, y):
        # flat areas so the rle packets get long runs as well as raw stretches
        if (x // 6 + y // 4) % 2 == 0:
            return (200, 30, 90)
        return ((x * 37) & 255, (y * 23) & 255, (x * y) & 255)

    def header(image_type, depth, descriptor, map_type=0, map_first=0, map_length=0, map_bits=0, id_text=b""):
        return struct.pack("<BBBHHBHHHHBB", len(id_text), map_type, image_type, map_first, map_length, map_bits,
                           0, 0, W, H, depth, descriptor) + id_text

    def rows(top_down):
        return range(H) if top_down else range(H - 1, -1, -1)

    def rle(pixels, bpp):
        out = bytearray()
        i = 0
        while i < len(pixels):
            run = 1
            while i + run < len(pixels) and run < 128 and pixels[i + run] == pixels[i]:
                run += 1
            if run > 1:
                out.append(0x80 | (run - 1))
                out += pixels[i]
                i += run
            else:
                j = i
                while j < len(pixels) and j - i < 128 and (j + 1 >= len(pixels) or pixels[j + 1] != pixels[j]):
                    j += 1
                j = max(j, i + 1)
                out.append(j - i - 1)
                for p in pixels[i:j]:
                    out += p
                i = j
        return bytes(out)

    expected = [argb(255, *color(x, y)) for y in range(H) for x in range(W)]

    for top_down in (False, True):
        tag = "top" if top_down else "bottom"
        desc = 0x20 if top_down else 0
        pixels = [bytes((color(x, y)[2], color(x, y)[1], color(x, y)[0])) for y in rows(top_down) for x in range(W)]
        save("rgb24_%s.tga" % tag, header(2, 24, desc, id_text=b"openrast") + b"".join(pixels), W, H, expected)
        save("rgb24_rle_%s.tga" % tag, header(10, 24, desc) + rle(pixels, 3), W, H, expected)

    # 32 bit with alpha, top down
    alpha = lambda x, y: (x * 9 + y) & 255
    pixels = [bytes((color(x, y)[2], color(x, y)[1], color(x, y)[0], alpha(x, y))) for y in range(H) for x in range(W)]
    save("rgba32_rle.tga", header(10, 32, 0x28) + rle(pixels, 4), W, H,
         [argb(alpha(x, y), *color(x, y)) for y in range(H) for x in range(W)])

    # 32 bit that says it has no alpha bits: alpha is ignored
    pixels = [bytes((color(x, y)[2], color(x, y)[1], color(x, y)[0], 0)) for y in range(H) for x in range(W)]
    save("rgbx32.tga", header(2, 32, 0x20) + b"".join(pixels), W, H, expected)

    # 16 bit a1r5g5b5
    def c16(x, y):
        r, g, b = color(x, y)
        return (r >> 3, g >> 3, b >> 3)
    expand = lambda c: (c << 3) | (c >> 2)
    pixels = [struct.pack("<H", 0x8000 | (c16(x, y)[0] << 10) | (c16(x, y)[1] << 5) | c16(x, y)[2]) for y in range(H) for x in range(W)]
    save("rgb16.tga", header(2, 16, 0x21) + b"".join(pixels), W, H,
         [argb(255, expand(c16(x, y)[0]), expand(c16(x, y)[1]), expand(c16(x, y)[2])) for y in range(H) for x in range(W)])

    # gray and gray rle, bottom up
    g = lambda x, y: (x * 11 + y * 7) & 255 if x % 5 else 40
    pixels = [bytes((g(x, y),)) for y in rows(False) for x in range(W)]
    gray_expected = [argb(255, g(x, y), g(x, y), g(x, y)) for y in range(H) for x in range(W)]
    save("gray8.tga", header(3, 8, 0) + b"".join(pixels), W, H, gray_expected)
    save("gray8_rle.tga", header(11, 8, 0) + rle(pixels, 1), W, H, gray_expected)

    # color mapped, 8 bit indexes into a 24 bit map that starts at entry 2
    palette = [((i * 41) & 255, (i * 97) & 255, (i * 13) & 255) for i in range(40)]
    index = lambda x, y: 2 + (x + y * 3) % 38
    color_map = b"".join(bytes((palette[i][2], palette[i][1], palette[i][0])) for i in range(2, 40))
    pixels = [bytes((index(x, y),)) for y in range(H) for x in range(W)]
    save("mapped8.tga", header(1, 8, 0x20, 1, 2, 38, 24) + color_map + b"".join(pixels), W, H,
         [argb(255, *palette[index(x, y)]) for y in range(H) for x in range(W)])


# ---- pnm ----

def pnm_fixtures():
    W, H = 13, 7
    rgb = lambda x, y: ((x * 19) & 255, (y * 37) & 255, (x * y * 5) & 255)
    expected = [argb(255, *rgb(x, y)) for y in range(H) for x in range(W)]

    save("color.ppm", b"P6\n# a comment\n%d %d\n255\n" % (W, H) + bytes(c for y in range(H) for x in range(W) for c in rgb(x, y)),
         W, H, expected)

    text = "P3\n# ascii\n%d %d\n255\n" % (W, H) + "\n".join(" ".join("%d %d %d" % rgb(x, y) for x in range(W)) for y in range(H)) + "\n"
    save("color_ascii.ppm", text.encode(), W, H, expected)

    # 16 bit samples, scaled down with rounding
    wide = lambda x, y: tuple(v * 257 + (x % 3) * 50 for v in rgb(x, y))
    data = b"P6 %d %d 65535\n" % (W, H) + b"".join(struct.pack(">HHH", *wide(x, y)) for y in range(H) for x in range(W))
    save("color16.ppm", data, W, H,
         [argb(255, *[(v * 255 + 65535 // 2) // 65535 for v in wide(x, y)]) for y in range(H) for x in range(W)])

    g = lambda x, y: (x * 7 + y * 31) & 255
    save("gray.pgm", b"P5 %d %d 255\n" % (W, H) + bytes(g(x, y) for y in range(H) for x in range(W)), W, H,
         [argb(255, g(x, y), g(x, y), g(x, y)) for y in range(H) for x in range(W)])

    # maxval 15
    s = lambda x, y: (x + y) % 16
    text = "P2\n%d %d\n15\n" % (W, H) + " ".join(str(s(x, y)) for y in range(H) for x in range(W)) + "\n"
    v8 = lambda v: (v * 255 + 7) // 15
    save("gray_ascii.pgm", text.encode(), W, H, [argb(255, v8(s(x, y)), v8(s(x, y)), v8(s(x, y))) for y in range(H) for x in range(W)])


# ---- jpeg ----

def build_jpeg_tool(work):
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jpeg_fixture_tool.c")
    tool = os.path.join(work, "jpeg_fixture_tool")
    cc = os.environ.get("CC", "cc")
    result = subprocess.run([cc, "-O2", "-o", tool, source, "-ljpeg"], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit("could not compile jpeg_fixture_tool.c, the jpeg fixtures need a C compiler and the libjpeg-turbo "
                 "headers (libjpeg-turbo8-dev on ubuntu):\n" + result.stderr)
    return tool


def muldiv255(a, b):
    t = a * b + 128
    return ((t >> 8) + t) >> 8


def jpeg_fixtures():
    work = tempfile.mkdtemp(prefix="openrast_jpeg_")
    try:
        tool = build_jpeg_tool(work)

        def make(name, width, height, components, pixel, *options):
            name = "jpeg_" + name  # the .argb files must not clash with those of the other formats
            raw_in = os.path.join(work, "in.raw")
            jpg = os.path.join(work, "out.jpg")
            raw_out = os.path.join(work, "out.raw")
            with open(raw_in, "wb") as f:
                f.write(bytes(v for y in range(height) for x in range(width) for v in pixel(x, y)))
            subprocess.run([tool, "encode", raw_in, str(width), str(height), str(components), jpg] + list(options), check=True)
            subprocess.run([tool, "decode", jpg, raw_out], check=True)
            with open(jpg, "rb") as f:
                data = f.read()
            with open(raw_out, "rb") as f:
                decoded = f.read()
            w, h, n = struct.unpack("<III", decoded[:12])
            assert (w, h) == (width, height), name
            samples = decoded[12:]
            expected = []
            for i in range(w * h):
                s = samples[i * n:(i + 1) * n]
                if n == 1:
                    expected.append(argb(255, s[0], s[0], s[0]))
                elif n == 3:
                    expected.append(argb(255, s[0], s[1], s[2]))
                else:
                    # every 4 component jpeg counts as inverted (adobe) cmyk, pillow's formula
                    k = s[3]
                    expected.append(argb(255, *[k - muldiv255(255 - c, k) for c in s[:3]]))
            save(name, data, width, height, expected)

        W, H = 23, 19

        # smooth gradients with some edges, so every coefficient band has something to code
        def rgb(x, y):
            edge = 90 if (x // 7 + y // 5) % 2 else 0
            return ((x * 11 + edge) & 255, (y * 13 + x * 3) & 255, (200 - x * 5 - y * 4 + edge // 2) & 255)

        def gray(x, y):
            return ((x * 9 + y * 7 + (60 if (x + y) % 9 < 3 else 0)) & 255,)

        def cmyk(x, y):
            return ((x * 11) & 255, (y * 13) & 255, (x * 5 + y * 6) & 255, (255 - x * 4 - y * 3) & 255)

        # chroma subsampling, sampling factors of y, cb, cr
        for tag, sampling in (("444", "1x1,1x1,1x1"), ("422", "2x1,1x1,1x1"), ("420", "2x2,1x1,1x1"),
                              ("440", "1x2,1x1,1x1"), ("411", "4x1,1x1,1x1"), ("3x1", "3x1,1x1,1x1"),
                              ("1x4", "1x4,1x1,1x1"), ("mixed", "2x2,1x2,2x1")):
            make("sub%s.jpg" % tag, W, H, 3, rgb, "sampling=" + sampling)

        make("q100.jpg", W, H, 3, rgb, "quality=100")
        make("q5.jpg", W, H, 3, rgb, "quality=5")
        make("q16.jpg", W, H, 3, rgb, "q16=1")
        make("optimized.jpg", W, H, 3, rgb, "optimize=1")
        make("restart1.jpg", W, H, 3, rgb, "restart=1")
        make("restart_rows.jpg", W, H, 3, rgb, "restart_rows=1", "sampling=1x1,1x1,1x1")
        make("nomarker.jpg", W, H, 3, rgb, "jfif=0")
        make("one_table.jpg", W, H, 3, rgb, "tables=0,0,0", "ids=0,1,2")
        make("rgb.jpg", W, H, 3, rgb, "space=rgb")
        make("rgb_ids.jpg", W, H, 3, rgb, "space=rgb", "adobe=0", "ids=82,71,66")
        make("gray.jpg", W, H, 1, gray)
        make("gray_progressive.jpg", W, H, 1, gray, "progressive=1")
        make("cmyk.jpg", W, H, 4, cmyk, "space=cmyk")
        make("ycck.jpg", W, H, 4, cmyk, "space=ycck", "sampling=2x2,1x1,1x1,2x2")
        make("progressive.jpg", W, H, 3, rgb, "progressive=1")
        make("progressive_444_restart.jpg", W, H, 3, rgb, "progressive=1", "sampling=1x1,1x1,1x1", "restart=2")
        make("progressive_cmyk.jpg", W, H, 4, cmyk, "space=cmyk", "progressive=1")
        # one sequential scan per component, then y split into two sequential scans that refine nothing
        make("multiscan.jpg", W, H, 3, rgb, "scans=0:0-63:0:0;1:0-63:0:0;2:0-63:0:0")
        make("multiscan_pair.jpg", W, H, 3, rgb, "sampling=2x1,1x1,1x1", "scans=0:0-63:0:0;1,2:0-63:0:0")
        # progressive with deeper successive approximation than libjpeg's standard script
        make("progressive_refine.jpg", W, H, 3, rgb, "scans=0,1,2:0-0:0:2;0:1-9:0:3;0:10-63:0:2;1:1-63:0:1;"
             "0,1,2:0-0:2:1;2:1-63:0:1;0:1-9:3:2;0:1-9:2:1;0:10-63:2:1;1:1-63:1:0;0,1,2:0-0:1:0;0:1-9:1:0;"
             "0:10-63:1:0;2:1-63:1:0")

        BW, BH = 100, 75
        def big(x, y):
            return ((x * 5 + y) & 255, (y * 3 + (x * x) // 40) & 255, ((x ^ y) * 2) & 255)
        make("big_progressive.jpg", BW, BH, 3, big, "progressive=1", "quality=85")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---- webp ----

def riff(*chunks):
    """a webp file with these chunks, (name, bytes) each"""
    body = b"WEBP"
    for name, data in chunks:
        body += name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) & 1)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def u24(v):
    return struct.pack("<I", v)[:3]


def webp_header(width, height, flags):
    """the chunk with the size of the whole picture, for files with alpha (0x10) or animations (0x02)"""
    return b"VP8X", bytes((flags, 0, 0, 0)) + u24(width - 1) + u24(height - 1)


def webp_chunk(data, name):
    """the bytes of a chunk in a webp file"""
    at = 12
    while at + 8 <= len(data):
        size, = struct.unpack("<I", data[at + 4:at + 8])
        if data[at:at + 4] == name:
            return data[at + 8:at + 8 + size]
        at += 8 + size + (size & 1)
    sys.exit("no %s in the webp file" % name)


class YesNoWriter:
    """the arithmetic coder of lossy webp, only for answers that are both as likely"""

    def __init__(self):
        self.low, self.range, self.count = 0, 255, 0

    def put(self, bit):
        split = 1 + ((self.range - 1) >> 1)
        if bit:
            self.low += split
            self.range -= split
        else:
            self.range = split
        while self.range < 128:
            self.range <<= 1
            self.low <<= 1
            self.count += 1

    def number(self, value, bits):
        for i in reversed(range(bits)):
            self.put(value >> i & 1)

    def maybe_signed(self, value, bits):
        """a number that may be missing, None"""
        self.put(value is not None)
        if value is not None:
            self.number(abs(value), bits)
            self.put(value < 0)

    def bytes(self):
        pad = -self.count % 8
        return (self.low << pad).to_bytes((self.count + 8 + pad) // 8, "big")


def webp_random_lossy(rng, width, height, level, steps=(None,) * 5, segments=None, simple=0, strength=0, sharpness=0,
                      deltas=None, parts=0, accepts=None):
    """
    a VP8 chunk with a header as wanted and random bits after it: the odds, the modes and all numbers. every sequence of bits
    means something in this format, and random ones have everything in them that the odds make likely

    segments: (map, absolute, levels, strengths). deltas: 8 changes of the strength. parts: 2^parts of them for the numbers.
    accepts says whether a file is long enough, to cut off what isn't needed
    """
    b = YesNoWriter()
    b.number(0, 2)
    b.put(segments is not None)
    if segments:
        with_map, absolute, levels, strengths = segments
        b.put(with_map)
        b.put(1)
        b.put(absolute)
        for v in levels:
            b.maybe_signed(v, 7)
        for v in strengths:
            b.maybe_signed(v, 6)
        if with_map:
            for _ in range(3):
                b.put(1)
                b.number(rng.randrange(60, 200), 8)
    b.put(simple)
    b.number(strength, 6)
    b.number(sharpness, 3)
    b.put(deltas is not None)
    if deltas is not None:
        b.put(1)
        for v in deltas:
            b.maybe_signed(v, 6)
    b.number(parts, 2)
    b.number(level, 7)
    for v in steps:
        b.maybe_signed(v, 4)
    b.put(1)
    blocks = ((width + 15) // 16) * ((height + 15) // 16)

    def noise(size):
        # no part begins with 255, that would be more than the coder's range
        return bytes([rng.randrange(255)] + [rng.randrange(256) for _ in range(size)])

    first = b.bytes() + noise(300 + 30 * blocks)
    others = [noise(500 + 900 * blocks) for _ in range(1 << parts)]

    def chunk():
        # the two highest bits of the size say how much bigger it could be shown, which nobody does
        frame = u24(1 << 4 | len(first) << 5) + b"\x9d\x01\x2a" + struct.pack("<HH", 1 << 14 | width, 2 << 14 | height) + first
        return frame + b"".join(u24(len(p)) for p in others[:-1]) + b"".join(others)

    for part in range(-1, len(others)):
        whole = first if part < 0 else others[part]
        few, enough = 1, len(whole)
        while few < enough:
            middle = (few + enough) // 2
            if part < 0:
                first = whole[:middle]
            else:
                others[part] = whole[:middle]
            if accepts(riff((b"VP8 ", chunk()))):
                enough = middle
            else:
                few = middle + 1
        if part < 0:
            first = whole[:enough]
        else:
            others[part] = whole[:enough]
    return chunk()


class BitWriter:
    """bits from the lowest of a byte to the highest"""

    def __init__(self):
        self.value, self.count = 0, 0

    def put(self, value, bits):
        self.value |= value << self.count
        self.count += bits

    def bytes(self):
        return self.value.to_bytes((self.count + 7) // 8, "little")


def huffman_code(lengths):
    """from {symbol: length} to {symbol: (bits, how many)}, a single symbol needs none"""
    code, table = 0, {}
    for length in range(1, 16):
        for symbol in sorted(s for s in lengths if lengths[s] == length):
            table[symbol] = (int(format(code, "0%db" % length)[::-1], 2), length)
            code += 1
        code <<= 1
    return {next(iter(table)): (0, 0)} if len(table) == 1 else table


def random_lengths(rng, symbols, longest):
    """a full code for these symbols"""
    if len(symbols) == 1:
        return {symbols[0]: 1}
    lengths = [1, 1]
    while len(lengths) < len(symbols):
        able = [i for i, length in enumerate(lengths) if length < longest]
        # often the last again, which makes some codes very long
        length = lengths.pop(able[-1] if rng.randrange(3) else rng.choice(able))
        lengths += [length + 1, length + 1]
    rng.shuffle(lengths)
    return dict(zip(symbols, lengths))


def write_code(rng, b, size, symbols):
    """a random huffman code for these symbols of size many, in one of the ways there are to write it"""
    symbols = sorted(symbols) or [rng.randrange(size)]
    if len(symbols) <= 2 and symbols[-1] < 256 and rng.randrange(4):
        b.put(1, 1)
        b.put(len(symbols) - 1, 1)
        short = symbols[0] < 2
        b.put(0 if short else 1, 1)
        b.put(symbols[0], 1 if short else 8)
        if len(symbols) == 2:
            b.put(symbols[1], 8)
        return huffman_code({s: 1 for s in symbols})

    lengths = random_lengths(rng, symbols, rng.randrange(max(1, (len(symbols) - 1).bit_length()), 16))
    row = [lengths.get(s, 0) for s in range(size)]
    # (symbol, more, bits of that): 16 repeats the last length that isn't 0, 17 and 18 are many zeros
    items, at, last = [], 0, 8
    while at < size:
        length, run = row[at], 1
        while at + run < size and row[at + run] == length:
            run += 1
        if length == 0 and run >= 3:
            n = rng.randrange(3, min(run, 138) + 1)
            items.append((18, n - 11, 7) if n >= 11 else (17, n - 3, 3))
        elif length == last and run >= 3:
            n = rng.randrange(3, min(run, 6) + 1)
            items.append((16, n - 3, 2))
        else:
            n = 1
            items.append((length, 0, 0))
            last = length or last
        at += n
    # the zeros at the end can be left out when the file says how many items there are
    short = len(items)
    while items[short - 1][0] in (0, 17, 18):
        short -= 1
    cut = short >= 2 and rng.randrange(2)
    if cut:
        items = items[:short]
    used = random_lengths(rng, sorted({s for s, _, _ in items}), 7)
    code = huffman_code(used)
    order = [used.get(s, 0) for s in (17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)]
    while len(order) > 4 and order[-1] == 0:
        order.pop()
    b.put(0, 1)
    b.put(len(order) - 4, 4)
    for length in order:
        b.put(length, 3)
    b.put(1 if cut else 0, 1)
    if cut:
        bits = next(i for i in range(8) if (short - 2) >> (2 + 2 * i) == 0)
        b.put(bits, 3)
        b.put(short - 2, 2 + 2 * bits)
    for symbol, more, bits in items:
        b.put(*code[symbol])
        b.put(more, bits)
    return huffman_code(lengths)


def amount(value):
    """how lengths and distances are written: a symbol, more and the bits of that"""
    value -= 1
    if value < 4:
        return value, 0, 0
    bits = value.bit_length() - 2
    return 2 * bits + (value >> bits), value & ((1 << bits) - 1), bits


# the pixels a copy can come from with the smallest numbers, as pixels to the left and rows up: the closest first
CLOSE = sorted(((x, y) for y in range(8) for x in range(-7, 9) if y > 0 or x > 0), key=lambda p: (p[0] ** 2 + p[1] ** 2, abs(p[0]), p[0] < 0))


def tiles(size, bits):
    return (size + (1 << bits) - 1) >> bits


def write_pixels(rng, b, width, height, whole=False, cache=0, groups=0, group_numbers=0, colors=256, distances=None, given=None):
    """
    a picture in lossless webp: random pixels, copies and colors from the cache of 2^cache colors
    whole: the picture itself, which can have several groups of codes, in tiles. group_numbers: how many the file counts, some without a tile
    colors: how many different values the channels mostly have
    distances: numbers of close pixels to copy from, one after the other. given: numbers in green and red to write instead of random pixels
    """
    b.put(1 if cache else 0, 1)
    if cache:
        b.put(cache, 4)
    group_of, tile_bits = None, 0
    if whole:
        b.put(1 if groups else 0, 1)
        if groups:
            tile_bits = rng.randrange(2, 5)
            b.put(tile_bits - 2, 3)
            last = max(group_numbers, 2 * groups) - 1
            numbers = [last] + rng.sample(range(last), groups - 1)
            group_of = [rng.choice(numbers) for _ in range(tiles(width, tile_bits) * tiles(height, tile_bits) - 1)] + [last]
            write_pixels(rng, b, tiles(width, tile_bits), tiles(height, tile_bits), given=group_of)

    steps, at, total = [], 0, width * height # what to write: the group and its five codes' symbols
    distances = list(distances or [])
    while at < total:
        group = group_of[(at // width >> tile_bits) * tiles(width, tile_bits) + (at % width >> tile_bits)] if group_of else 0
        kind = rng.randrange(10)
        count = 1
        if given is not None:
            symbols = [(0, given[at] & 255, 0, 0), (1, given[at] >> 8, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0)]
        elif at < min(total, 8 * width) and distances or kind < 6 or at == 0:
            symbols = [(c, rng.randrange(256 if rng.randrange(9) == 0 else colors), 0, 0) for c in range(4)]
        elif kind < 9 or not cache:
            count = min(total - at, rng.randrange(1, 5) if rng.randrange(4) else rng.randrange(1, 400))
            number = distances.pop() if distances else rng.randrange(1, 121) if rng.randrange(3) else rng.randrange(121, 121 + at)
            distance = number - 120
            if number <= 120:
                x, y = CLOSE[number - 1]
                distance = max(1, y * width + x)
            if distance > at:
                number = 120 + 1
            symbol, more, bits = amount(count)
            symbols = [(0, 256 + symbol, more, bits), (4,) + amount(number)]
        else:
            symbols = [(0, 280 + rng.randrange(1 << cache), 0, 0)]
        steps.append((group, symbols))
        at += count

    codes = []
    for group in range(max(group_of) + 1 if group_of else 1):
        codes.append([])
        for c in range(5):
            size = (280 + (1 << cache if cache else 0), 256, 256, 256, 40)[c]
            used = {s[1] for g, symbols in steps if g == group for s in symbols if s[0] == c}
            if used and rng.randrange(3) == 0:
                used |= {rng.randrange(size) for _ in range(4)}
            codes[-1].append(write_code(rng, b, size, used))
    for group, symbols in steps:
        for c, symbol, more, bits in symbols:
            b.put(*codes[group][c][symbol])
            b.put(more, bits)


GUESS, COLORS, SUBTRACT_GREEN, PALETTE = range(4)


def webp_random_lossless(rng, width, height, transforms=(), header=True, alpha=1, **pixels):
    """
    a VP8L chunk with random pixels in it
    transforms: (kind,), the first two with the bits of their tiles, a palette with its size. alpha: 0 when the header says that all is opaque
    """
    b = BitWriter()
    if header:
        b.put(0x2F, 8)
        b.put(width - 1, 14)
        b.put(height - 1, 14)
        b.put(alpha, 1)
        b.put(0, 3)
    for kind, *number in transforms:
        b.put(1, 1)
        b.put(kind, 2)
        if kind in (GUESS, COLORS):
            bits, = number
            b.put(bits - 2, 3)
            write_pixels(rng, b, tiles(width, bits), tiles(height, bits), cache=rng.choice((0, 0, 3)))
        elif kind == PALETTE:
            size, = number
            b.put(size - 1, 8)
            write_pixels(rng, b, size, 1)
            width = tiles(width, 0 if size > 16 else 1 if size > 4 else 2 if size > 2 else 3)
    b.put(0, 1)
    write_pixels(rng, b, width, height, whole=True, **pixels)
    return b.bytes()


def webp_fixtures():
    try:
        from PIL import Image, features
    except ImportError:
        sys.exit("the webp fixtures need Pillow, pip install pillow")
    if not features.check("webp"):
        sys.exit("the webp fixtures need a Pillow that can read and write webp")

    def decode(data):
        with Image.open(io.BytesIO(data)) as image:
            return image.size, image.convert("RGBA").tobytes()

    def accepts(data):
        try:
            decode(data)
            return True
        except OSError:
            return False

    def make(name, data):
        (width, height), rgba = decode(data)
        expected = [argb(rgba[i + 3], rgba[i], rgba[i + 1], rgba[i + 2]) for i in range(0, len(rgba), 4)]
        save("webp_" + name + ".webp", data, width, height, expected)
        return data

    def picture(width, height, mode, pixel):
        return Image.frombytes(mode, (width, height), bytes(v & 255 for y in range(height) for x in range(width) for v in pixel(x, y)))

    def encode(name, image, **options):
        f = io.BytesIO()
        image.save(f, "WEBP", **options)
        return make(name, f.getvalue())

    W, H = 39, 27
    rng = random.Random(2)
    grain = [rng.randrange(-9, 10) for _ in range(101 * 101)]

    def photo(x, y):
        # smooth, with an edge across and a bit of grain in one corner
        edge = 90 if x + 2 * y > 60 else 0
        more = grain[y * 101 + x] if x > 20 else 0
        return (x * 5 + more + edge, 230 - y * 4 + more - edge, (x * x + y * y) // 12 + more)

    def seen_through(x, y):
        return photo(x, y) + (max(0, 255 - 14 * abs(x - 2 * y + 5)) if y < 20 else x * 6,)

    # lossy, from few to many numbers
    for quality in (2, 40, 85, 100):
        encode("q%d" % quality, picture(W, H, "RGB", photo), quality=quality, method=4)
    encode("big_q60", picture(100, 75, "RGB", photo), quality=60, method=6)
    encode("1x1", picture(1, 1, "RGB", lambda x, y: (200, 30, 90)), quality=90)
    encode("16x33", picture(16, 33, "RGB", photo), quality=70)
    with_alpha = encode("alpha", picture(W, H, "RGBA", seen_through), quality=75, alpha_quality=100)
    encode("alpha_q20", picture(W, H, "RGBA", seen_through), quality=75, alpha_quality=20)

    # every setting there is, with random bits. the seeds give the files that notice the most mistakes in a decoder, out of 250 each
    settings = (
        (93, 40, 41, dict(level=100)),
        (166, 52, 33, dict(level=70, simple=1, strength=20, sharpness=3)),
        (88, 45, 45, dict(level=90, strength=63, parts=1)),
        (59, 39, 50, dict(level=110, strength=12, sharpness=5, steps=(-3, 7, -15, 15, 4), parts=2)),
        (192, 33, 64, dict(level=80, strength=30, sharpness=7, deltas=(2, None, -5, 9, 12, -3, None, 4), parts=3)),
        (222, 50, 40, dict(level=60, strength=1, sharpness=1, segments=(True, True, (60, 110, 30, None), (40, 15, 1, 63)))),
        (153, 60, 35, dict(level=60, strength=40, sharpness=5, segments=(True, False, (-60, 60, None, -59), (-41, None, 55, -40)),
                           deltas=(None, 1, 1, 1, -1, 1, 1, 1))),
        (183, 60, 35, dict(level=60, strength=40, sharpness=5, segments=(True, False, (-60, 60, None, -59), (-41, None, 55, -40)),
                           deltas=(None, 1, 1, 1, -1, 1, 1, 1))),
        (77, 47, 31, dict(level=127, simple=1, strength=45, segments=(False, False, (-100, 9, 9, 9), (3, 9, 9, 9)), steps=(None, 15, None, None, -15))),
        (202, 48, 30, dict(level=0, steps=(-9, -9, 9, None, -9), strength=8)),
        (27, 30, 48, dict(level=50, strength=0, segments=(True, True, (60, 100, 30, 80), (9, 20, 30, 40)))),
        (8, 16, 80, dict(level=35, strength=15)),
    )
    for i, (seed, width, height, options) in enumerate(settings):
        make("random_%d" % i, riff((b"VP8 ", webp_random_lossy(random.Random(seed), width, height, accepts=accepts, **options))))

    # alpha as it is and compressed, with every way to guess it
    lossy = webp_chunk(with_alpha, b"VP8 ")
    for guess in range(4):
        rng = random.Random(200 + guess)
        raw = bytes([guess << 2]) + bytes((x * 7 + y * 3 + rng.randrange(4)) & 255 if x % 5 else rng.randrange(256) for y in range(H) for x in range(W))
        packed = bytes([guess << 2 | 1]) + webp_random_lossless(rng, W, H, ((PALETTE, 14),) if guess % 2 else ((GUESS, 3), (SUBTRACT_GREEN,)), header=False)
        make("alpha_raw_%d" % guess, riff(webp_header(W, H, 0x10), (b"ALPH", raw), (b"VP8 ", lossy)))
        make("alpha_packed_%d" % guess, riff(webp_header(W, H, 0x10), (b"ALPH", packed), (b"VP8 ", lossy)))

    # lossless, as libwebp writes it
    encode("lossless", picture(W, H, "RGBA", seen_through), lossless=True, quality=100, method=6, exact=True)
    encode("lossless_fast", picture(W, H, "RGB", photo), lossless=True, quality=0, method=0)
    for colors in (2, 4, 16, 200):
        rng = random.Random(300 + colors)
        palette = [tuple(rng.randrange(256) for _ in range(4)) for _ in range(colors)]
        encode("palette%d" % colors, picture(W, H, "RGBA", lambda x, y: palette[(x // 3 + y // 2 * 5 + x * y // 40) % colors]), lossless=True, exact=True)

    # and as it doesn't: every transform in any order, tiles of all sizes, many codes, copies from everywhere. the seeds as above
    settings = (
        (81, 37, 40, dict(transforms=((GUESS, 2),), distances=range(1, 121))),
        (70, W, H, dict(transforms=((COLORS, 3), (GUESS, 4)), cache=5, groups=5)),
        (163, W, H, dict(transforms=((SUBTRACT_GREEN,), (COLORS, 2), (GUESS, 2)), cache=1, colors=9, alpha=0)),
        (55, W, H, dict(transforms=((PALETTE, 16), (GUESS, 2)), groups=3, colors=30)),
        (181, W, H, dict(transforms=((GUESS, 3), (PALETTE, 3)), cache=11, colors=200)),
        (129, W, H, dict(transforms=((PALETTE, 2), (COLORS, 5), (SUBTRACT_GREEN,)))),
        (209, W, H, dict(transforms=((GUESS, 9), (PALETTE, 256), (SUBTRACT_GREEN,), (COLORS, 9)), cache=8, groups=2)),
        (26, 3, 61, dict(transforms=((COLORS, 2),), cache=10, groups=6)),
        (23, 300, 2, dict(colors=3, cache=4)),
        (181, 131, 17, dict(transforms=((GUESS, 3),))),
        (81, W, H, dict(transforms=((PALETTE, 11),), groups=2)),
        (91, 23, 20, dict(groups=3, group_numbers=257)),
    )
    for i, (seed, width, height, options) in enumerate(settings):
        make("built_%d" % i, riff((b"VP8L", webp_random_lossless(random.Random(seed), width, height, **options))))

    # of an animation the first picture counts. it can be smaller than the others
    def frame(x, y, width, height, *chunks):
        data = b"".join(name + struct.pack("<I", len(c)) + c + b"\0" * (len(c) & 1) for name, c in chunks)
        return b"ANMF", u24(x // 2) + u24(y // 2) + u24(width - 1) + u24(height - 1) + u24(100) + b"\0" + data

    rng = random.Random(500)
    small = webp_random_lossless(rng, 21, 10, ((PALETTE, 16),))
    animation = webp_header(W, H, 0x12), (b"ANIM", b"\xff\xff\xff\xff\0\0")
    other = frame(0, 0, 5, 5, (b"VP8L", webp_random_lossless(rng, 5, 5)))
    make("animation", riff(*animation, frame(6, 14, 21, 10, (b"VP8L", small)), other))
    make("animation_alpha", riff(*animation, frame(0, 0, W, H, (b"ALPH", webp_chunk(with_alpha, b"ALPH")), (b"VP8 ", lossy)), other))
    # chunks nobody knows
    make("unknown_chunks", riff(webp_header(W, H, 0x10), (b"what", b"is this"), (b"ICCP", b"even"), (b"ALPH", webp_chunk(with_alpha, b"ALPH")),
                                (b"VP8 ", lossy), (b"EXIF", b"!")))


def main():
    os.makedirs(OUT, exist_ok=True)
    png_fixtures()
    tga_fixtures()
    pnm_fixtures()
    jpeg_fixtures()
    webp_fixtures()
    with open(os.path.join(OUT, "manifest.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print("wrote %d fixtures to %s" % (len(manifest), os.path.normpath(OUT)))


if __name__ == "__main__":
    main()
