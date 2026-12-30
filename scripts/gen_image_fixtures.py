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

usage: python3 scripts/gen_image_fixtures.py [out_dir]
"""

import io
import os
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


def main():
    os.makedirs(OUT, exist_ok=True)
    png_fixtures()
    tga_fixtures()
    pnm_fixtures()
    jpeg_fixtures()
    with open(os.path.join(OUT, "manifest.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print("wrote %d fixtures to %s" % (len(manifest), os.path.normpath(OUT)))


if __name__ == "__main__":
    main()
