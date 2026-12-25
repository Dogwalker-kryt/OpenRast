#!/usr/bin/env python3
"""
Generates test models for OpenRast.

usage: gen_test_models.py <out.obj> [<out.obj> ...]

The model is picked by the file name:
    torus.obj       ~2.3k triangles, quads with v/vt/vn and vertex colors
    cube.obj        8 vertices, negative indexes, v//vn, CRLF line endings
    knot_100k.obj   ~100k triangles, (2,3) torus knot, lots of self overlap
    knot_400k.obj   ~400k triangles, same knot but denser
    textured_torus.obj  torus with 3 materials: a png texture, an rle tga texture and a plain color,
                        writes textured_torus.mtl, checker.png and bricks.tga next to it
    checker_plane.obj   big plane with a repeating checker texture, shows what mip mapping is for
    bumpy_torus.obj     torus with normal maps: tiles with a gray bump (height) map and rivets with an rgb
                        normal map, writes bumpy_torus.mtl, tiles.png, tiles_height.png, rivets.png and
                        rivets_normal.png next to it
    lattice_torus.obj   torus of perforated metal, a cutout: map_d gives its round holes, writes
                        lattice_torus.mtl, brass.png and holes.png next to it
    material_spheres.obj  rows of gold, copper and blue plastic spheres, polished on the left and dull on the
                        right (Pm and Pr), for -shade pbr. writes material_spheres.mtl next to it
    room.obj            a room with a red and a blue wall, open to the front and with a hole in the ceiling for the
                        sun, for the light that surfaces give each other. writes room.mtl next to it
    neon_knot.obj       the knot as a thin tube that glows in all colors, and white spheres, for the light that it
                        gives them and the ground at dusk. writes neon_knot.mtl and hues.png next to it
    glass_balls.obj     a circle of 8 glass balls in all colors that cut through each other, with a lamp or a golden
                        ball in each, for what can be seen through. writes glass_balls.mtl next to it
"""

import math
import os
import struct
import sys
import zlib


def torus(f, R=1.0, r=0.4, N=48, M=24):
    f.write("# test torus\no torus\n")
    for i in range(N):
        for j in range(M):
            u, v = 2 * math.pi * i / N, 2 * math.pi * j / M
            x = (R + r * math.cos(v)) * math.cos(u)
            y = r * math.sin(v)
            z = (R + r * math.cos(v)) * math.sin(u)
            f.write(f"v {x:.5f} {y:.5f} {z:.5f} 0.95 {0.55 + 0.4 * i / N:.2f} 0.25\n")
            f.write(f"vt {i / N:.4f} {j / M:.4f}\n")
            f.write(f"vn {math.cos(v) * math.cos(u):.4f} {math.sin(v):.4f} {math.cos(v) * math.sin(u):.4f}\n")
    for i in range(N):
        for j in range(M):
            a = i * M + j + 1
            b = ((i + 1) % N) * M + j + 1
            c = ((i + 1) % N) * M + (j + 1) % M + 1
            d = i * M + (j + 1) % M + 1
            f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c} {d}/{d}/{d}\n")


def cube(f):
    f.write("# cube\r\nmtllib cube.mtl\r\n")
    for x in (-1, 1):
        for y in (-1, 1):
            for z in (-1, 1):
                f.write(f"  v {x} {y} {z}\r\n")
    faces = [
        ((1, 2, 4, 3), (-1, 0, 0)),
        ((5, 7, 8, 6), (1, 0, 0)),
        ((1, 5, 6, 2), (0, -1, 0)),
        ((3, 4, 8, 7), (0, 1, 0)),
        ((1, 3, 7, 5), (0, 0, -1)),
        ((2, 6, 8, 4), (0, 0, 1)),
    ]
    for _, n in faces:
        f.write("vn {} {} {}\r\n".format(*n))
    # negative indexes count back from the end of what was read so far: 8 vertices, 6 normals
    for i, (face, _) in enumerate(faces):
        f.write("f " + " ".join(f"{k - 9}//{i - 6}" for k in face) + "  # quad\r\n")


def knot_rings(N, M, p=2, q=3, r=0.35):
    """a tube along a (p,q) torus knot: N rings of M points"""
    def curve(t):
        return ((2 + math.cos(q * t)) * math.cos(p * t),
                (2 + math.cos(q * t)) * math.sin(p * t),
                math.sin(q * t))

    def normalize(v):
        length = math.sqrt(sum(x * x for x in v))
        return [x / length for x in v]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    for i in range(N):
        t = 2 * math.pi * i / N
        P, Q = curve(t), curve(t + 1e-4)
        T = normalize([Q[k] - P[k] for k in range(3)])
        B = normalize(cross(T, P))
        Nn = cross(B, T)
        angles = [2 * math.pi * j / M for j in range(M)]
        yield [[P[k] + r * (math.cos(a) * Nn[k] + math.sin(a) * B[k]) for k in range(3)] for a in angles]


def rainbow(h):
    """a color for every h from 0 to 1, and the same one again at 1"""
    return [0.5 + 0.5 * math.cos(2 * math.pi * (h - k / 3)) for k in range(3)]


def knot(f, N, M):
    f.write("# (2,3) torus knot\no knot\n")
    for i, ring in enumerate(knot_rings(N, M)):
        color = rainbow(i / N)
        for x, y, z in ring:
            f.write(f"v {x:.5f} {y:.5f} {z:.5f} {color[0]:.3f} {color[1]:.3f} {color[2]:.3f}\n")

    for i in range(N):
        for j in range(M):
            a = i * M + j + 1
            b = ((i + 1) % N) * M + j + 1
            c = ((i + 1) % N) * M + (j + 1) % M + 1
            d = i * M + (j + 1) % M + 1
            # counter clockwise seen from outside the tube
            f.write(f"f {a} {d} {c} {b}\n")


# ---- textures, written without any image library ----

def write_png(path, width, height, pixel):
    """pixel(x, y) -> (r, g, b), 8 bit rgb, every row with filter type 1 (sub)"""
    raw = bytearray()
    for y in range(height):
        raw.append(1)
        prev = (0, 0, 0)
        for x in range(width):
            p = pixel(x, y)
            raw.extend((p[k] - prev[k]) & 255 for k in range(3))
            prev = p

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
        f.write(chunk(b"IEND", b""))


def write_tga_rle(path, width, height, pixel):
    """pixel(x, y) -> (r, g, b), run length encoded 24 bit, bottom row first like most tga files"""
    pixels = [bytes((pixel(x, y)[2], pixel(x, y)[1], pixel(x, y)[0])) for y in range(height - 1, -1, -1) for x in range(width)]
    out = bytearray(struct.pack("<BBBHHBHHHHBB", 0, 0, 10, 0, 0, 0, 0, 0, width, height, 24, 0))
    i = 0
    while i < len(pixels):
        run = 1
        while i + run < len(pixels) and run < 128 and pixels[i + run] == pixels[i]:
            run += 1
        if run > 1:
            out.append(0x80 | (run - 1))
            out += pixels[i]
        else:
            # raw packet up to the next repeat
            while i + run < len(pixels) and run < 128 and pixels[i + run] != pixels[i + run - 1]:
                run += 1
            if i + run < len(pixels) and run > 1 and pixels[i + run] == pixels[i + run - 1]:
                run -= 1
            out.append(run - 1)
            for p in pixels[i:i + run]:
                out += p
        i += run
    with open(path, "wb") as f:
        f.write(out)


def checker_pixel(x, y, size=256, squares=8):
    """light and dark squares, tinted across the image so you can see which way it is mapped, with grid lines"""
    cell = size // squares
    light = ((x // cell) + (y // cell)) % 2 == 0
    base = 235 if light else 70
    if x % cell == 0 or y % cell == 0:
        base = 25
    tint = (0.55 + 0.45 * x / size, 0.55 + 0.45 * (size - y) / size, 0.95)
    return tuple(int(base * t) for t in tint)


def brick_pixel(x, y):
    """128 x 64: 4 rows of bricks, every other row shifted by half a brick, grey mortar"""
    row = y // 16
    shifted = x + (16 if row % 2 else 0)
    if y % 16 < 2 or shifted % 32 < 2:
        return (150, 145, 140)
    noise = ((shifted // 32) * 37 + row * 59 + (x * 7 + y * 13) % 11) % 23
    return (160 + noise * 2, 60 + noise, 45 + noise // 2)


def textured_torus(f, R=1.0, r=0.4, N=64, M=32):
    directory = os.path.dirname(f.name)
    write_png(os.path.join(directory, "checker.png"), 256, 256, checker_pixel)
    write_tga_rle(os.path.join(directory, "bricks.tga"), 128, 64, brick_pixel)
    with open(os.path.join(directory, "textured_torus.mtl"), "w") as m:
        m.write("# made by gen_test_models.py\n")
        m.write("newmtl checker\nKd 1 1 1\nmap_Kd checker.png\n\n")
        m.write("newmtl bricks\nKd 1 0.9 0.85\nmap_Kd -s 1 1 1 bricks.tga\n\n")
        m.write("newmtl plain\nKd 0.2 0.45 0.9\n")

    f.write("# textured torus\nmtllib textured_torus.mtl\no torus\n")
    for i in range(N):
        for j in range(M):
            u, v = 2 * math.pi * i / N, 2 * math.pi * j / M
            x = (R + r * math.cos(v)) * math.cos(u)
            y = r * math.sin(v)
            z = (R + r * math.cos(v)) * math.sin(u)
            f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
            f.write(f"vn {math.cos(v) * math.cos(u):.4f} {math.sin(v):.4f} {math.cos(v) * math.sin(u):.4f}\n")
    # one more row and column of uvs than vertices, so the seam goes from u = 1 back to u = 0 cleanly
    for i in range(N + 1):
        for j in range(M + 1):
            f.write(f"vt {6 * i / N:.5f} {2 * j / M:.5f}\n")

    current = None
    for i in range(N):
        for j in range(M):
            material = "checker" if i < N // 2 else ("bricks" if j < M // 2 else "plain")
            if material != current:
                f.write(f"usemtl {material}\n")
                current = material
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            refs = []
            for ci, cj in corners:
                vertex = (ci % N) * M + (cj % M) + 1
                uv = ci * (M + 1) + cj + 1
                refs.append(f"{vertex}/{uv}/{vertex}")
            f.write("f " + " ".join(refs) + "\n")


def tile_height(x, y, size=256, tiles=4, grout=5, bevel=7):
    """1 on the tiles, 0 in the grout between them, with a rounded bevel along the edges"""
    cell = size // tiles
    edge = min(x % cell, cell - 1 - x % cell, y % cell, cell - 1 - y % cell) - grout / 2
    if edge <= 0:
        return 0.0
    t = min(edge / bevel, 1.0)
    return math.sin(t * math.pi / 2)


def tile_pixel(x, y, size=256, tiles=4):
    """terracotta tiles, every one a little different, in light grout"""
    if tile_height(x, y) == 0.0:
        return (200, 196, 186)
    cell = size // tiles
    k = ((x // cell) * 7 + (y // cell) * 13) % 5
    grain = ((x * 31 + y * 17) % 13) - 6
    return (178 + 9 * k + grain, 92 + 6 * k + grain, 62 + 3 * k + grain)


def rivet_normal(x, y, size=256, count=8, radius=11.0):
    """a plate with a grid of round rivets at the point (x, y): the normal of a sphere cap inside, flat outside.
    y points up"""
    cell = size / count
    dx = x % cell - cell / 2
    dy = -(y % cell - cell / 2)
    r2 = dx * dx + dy * dy
    if r2 >= radius * radius:
        return (0.0, 0.0, 1.0)
    # a flat cap: the sphere is wider than the rivet
    sphere = radius * 1.6
    z = math.sqrt(sphere * sphere - r2)
    return (dx / sphere, dy / sphere, z / sphere)


def rivet_samples(x, y, steps=4):
    """the normals at steps x steps points inside pixel (x, y), so the edges of the rivets come out smooth"""
    return [rivet_normal(x + (i + 0.5) / steps, y + (j + 0.5) / steps) for i in range(steps) for j in range(steps)]


def rivet_normal_pixel(x, y):
    samples = rivet_samples(x, y)
    n = [sum(s[k] for s in samples) for k in range(3)]
    length = math.sqrt(sum(c * c for c in n))
    return tuple(max(0, min(255, round(c / length * 127.5 + 127.5))) for c in n)


def rivet_pixel(x, y):
    """brushed steel, a little darker on the rivets"""
    samples = rivet_samples(x, y)
    covered = sum(1 for s in samples if s[2] < 1.0) / len(samples)
    brushed = ((y * 7 + (x // 3) * 3) % 9) - 4
    base = round(150 + brushed - 12 * covered)
    return (base - 6, base, base + 8)


def bumpy_torus(f, R=1.0, r=0.4, N=96, M=48):
    directory = os.path.dirname(f.name)
    write_png(os.path.join(directory, "tiles.png"), 256, 256, tile_pixel)
    write_png(os.path.join(directory, "tiles_height.png"), 256, 256,
              lambda x, y: (round(tile_height(x, y) * 255),) * 3)
    write_png(os.path.join(directory, "rivets.png"), 256, 256, rivet_pixel)
    write_png(os.path.join(directory, "rivets_normal.png"), 256, 256, rivet_normal_pixel)
    with open(os.path.join(directory, "bumpy_torus.mtl"), "w") as m:
        m.write("# made by gen_test_models.py\n")
        # Pr and Pm are for -shade pbr: the tiles are glazed, the rivets are metal
        m.write("newmtl tiles\nKd 1 1 1\nmap_Kd tiles.png\nbump -bm 1.5 tiles_height.png\nPr 0.25\n\n")
        m.write("newmtl rivets\nKd 1 1 1\nmap_Kd rivets.png\nnorm rivets_normal.png\nPm 1\nPr 0.3\n")

    f.write("# torus with normal maps\nmtllib bumpy_torus.mtl\no torus\n")
    for i in range(N):
        for j in range(M):
            u, v = 2 * math.pi * i / N, 2 * math.pi * j / M
            x = (R + r * math.cos(v)) * math.cos(u)
            y = r * math.sin(v)
            z = (R + r * math.cos(v)) * math.sin(u)
            f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
            f.write(f"vn {math.cos(v) * math.cos(u):.4f} {math.sin(v):.4f} {math.cos(v) * math.sin(u):.4f}\n")
    for i in range(N + 1):
        for j in range(M + 1):
            f.write(f"vt {8 * i / N:.5f} {2 * j / M:.5f}\n")

    current = None
    for i in range(N):
        for j in range(M):
            material = "tiles" if i < N // 2 else "rivets"
            if material != current:
                f.write(f"usemtl {material}\n")
                current = material
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            refs = []
            for ci, cj in corners:
                vertex = (ci % N) * M + (cj % M) + 1
                uv = ci * (M + 1) + cj + 1
                refs.append(f"{vertex}/{uv}/{vertex}")
            f.write("f " + " ".join(refs) + "\n")


def hole_alpha(x, y, size=256, holes=4, radius=21.0):
    """how solid the sheet is at texel (x, y): 0 in the round holes, 1 between them, with an edge a texel wide"""
    cell = size / holes
    dx = (x + 0.5) % cell - cell / 2
    dy = (y + 0.5) % cell - cell / 2
    return min(max(math.hypot(dx, dy) - radius + 0.5, 0.0), 1.0)


def brass_pixel(x, y, size=256):
    """warm metal with faint brushed streaks"""
    streak = (((x * 7 + y * 3) % 17) / 17 - 0.5) * 0.12
    shade = 0.88 + 0.08 * math.sin(2 * math.pi * 3 * y / size) + streak
    return tuple(max(0, min(255, round(c * shade))) for c in (214, 168, 86))


def lattice_torus(f, R=1.0, r=0.4, N=96, M=48):
    directory = os.path.dirname(f.name)
    write_png(os.path.join(directory, "brass.png"), 256, 256, brass_pixel)
    write_png(os.path.join(directory, "holes.png"), 256, 256, lambda x, y: (round(hole_alpha(x, y) * 255),) * 3)
    with open(os.path.join(directory, "lattice_torus.mtl"), "w") as m:
        m.write("# made by gen_test_models.py\n")
        m.write("newmtl lattice\nKd 1 1 1\nmap_Kd brass.png\nmap_d holes.png\nPm 1\nPr 0.3\n")

    # the texture repeats 10 times around the ring and 4 times around the tube, the holes come out about round
    f.write("# torus of perforated metal\nmtllib lattice_torus.mtl\no torus\nusemtl lattice\n")
    for i in range(N):
        for j in range(M):
            u, v = 2 * math.pi * i / N, 2 * math.pi * j / M
            x = (R + r * math.cos(v)) * math.cos(u)
            y = r * math.sin(v)
            z = (R + r * math.cos(v)) * math.sin(u)
            f.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
            f.write(f"vn {math.cos(v) * math.cos(u):.4f} {math.sin(v):.4f} {math.cos(v) * math.sin(u):.4f}\n")
    for i in range(N + 1):
        for j in range(M + 1):
            f.write(f"vt {10 * i / N:.5f} {4 * j / M:.5f}\n")
    for i in range(N):
        for j in range(M):
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            refs = []
            for ci, cj in corners:
                vertex = (ci % N) * M + (cj % M) + 1
                uv = ci * (M + 1) + cj + 1
                refs.append(f"{vertex}/{uv}/{vertex}")
            f.write("f " + " ".join(refs) + "\n")


# the metals are as they are in physics tables, turned from linear light into screen colors
SPHERE_ROWS = (("gold", "1 0.889 0.614", 1), ("copper", "0.98 0.819 0.759", 1), ("plastic", "0.06 0.25 0.8", 0))


def sphere(f, center, r, before, N=64, M=32):
    """
    writes a sphere of (M - 1) * N * 2 triangles without normals
    before: how many vertices there are already, returns how many there are then
    """
    for j in range(1, M):
        v = math.pi * j / M
        for i in range(N):
            u = 2 * math.pi * i / N
            f.write(f"v {center[0] + r * math.sin(v) * math.sin(u):.4f} {center[1] + r * math.cos(v):.4f} {center[2] + r * math.sin(v) * math.cos(u):.4f}\n")
    f.write(f"v {center[0]} {center[1] + r} {center[2]}\nv {center[0]} {center[1] - r} {center[2]}\n")
    top, bottom = before + (M - 1) * N + 1, before + (M - 1) * N + 2

    def ring(j, i):
        return before + 1 + (j - 1) * N + i % N

    for i in range(N):
        f.write(f"f {top} {ring(1, i)} {ring(1, i + 1)}\n")
        for j in range(1, M - 1):
            f.write(f"f {ring(j, i)} {ring(j + 1, i)} {ring(j + 1, i + 1)} {ring(j, i + 1)}\n")
        f.write(f"f {ring(M - 1, i)} {bottom} {ring(M - 1, i + 1)}\n")
    return bottom


def material_spheres(f, columns=6, r=0.45, N=64, M=32):
    with open(os.path.join(os.path.dirname(f.name), "material_spheres.mtl"), "w") as m:
        m.write("# made by gen_test_models.py\n")
        for name, color, metallic in SPHERE_ROWS:
            for column in range(columns):
                m.write(f"newmtl {name}_{column}\nKd {color}\nPm {metallic}\nPr {column / (columns - 1):.2f}\n")

    f.write("# spheres of different materials\nmtllib material_spheres.mtl\n")
    # all spheres share their normals
    normals = [(0.0, 1.0, 0.0)]
    for j in range(1, M):
        v = math.pi * j / M
        for i in range(N):
            u = 2 * math.pi * i / N
            normals.append((math.sin(v) * math.sin(u), math.cos(v), math.sin(v) * math.cos(u)))
    normals.append((0.0, -1.0, 0.0))
    for n in normals:
        f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")

    def ring(j, i):
        return 1 + (j - 1) * N + i % N

    faces = []
    for i in range(N):
        faces.append((0, ring(1, i), ring(1, i + 1)))
        for j in range(1, M - 1):
            faces.append((ring(j, i), ring(j + 1, i), ring(j + 1, i + 1), ring(j, i + 1)))
        faces.append((ring(M - 1, i), len(normals) - 1, ring(M - 1, i + 1)))

    for row, (name, _, _) in enumerate(SPHERE_ROWS):
        for column in range(columns):
            x, y = column - (columns - 1) / 2, (len(SPHERE_ROWS) - 1) / 2 - row
            f.write(f"o {name}_{column}\nusemtl {name}_{column}\n")
            for n in normals:
                f.write(f"v {x + r * n[0]:.4f} {y + r * n[1]:.4f} {r * n[2]:.4f}\n")
            before = (row * columns + column) * len(normals)
            for face in faces:
                f.write("f " + " ".join(f"{before + k + 1}//{k + 1}" for k in face) + "\n")


def checker_plane(f, size=20.0, repeats=12):
    directory = os.path.dirname(f.name)
    write_png(os.path.join(directory, "checker.png"), 256, 256, checker_pixel)
    with open(os.path.join(directory, "checker_plane.mtl"), "w") as m:
        m.write("newmtl floor\nKd 1 1 1\nmap_Kd checker.png\n")

    h = size / 2
    f.write("# checker plane\nmtllib checker_plane.mtl\nusemtl floor\n")
    f.write(f"v {-h} 0 {-h}\nv {h} 0 {-h}\nv {h} 0 {h}\nv {-h} 0 {h}\n")
    f.write(f"vt 0 0\nvt {repeats} 0\nvt {repeats} {repeats}\nvt 0 {repeats}\n")
    f.write("vn 0 1 0\n")
    f.write("f 1/1/1 4/4/1 3/3/1 2/2/1\n")


def room(f):
    with open(os.path.join(os.path.dirname(f.name), "room.mtl"), "w") as m:
        m.write("# made by gen_test_models.py\n")
        for name, color in (("white", "0.88 0.87 0.84"), ("floor", "0.8 0.76 0.7"), ("red", "0.85 0.2 0.14"), ("blue", "0.18 0.42 0.8")):
            m.write(f"newmtl {name}\nKd {color}\nPr 1\n")

    f.write("# a room with colored walls\nmtllib room.mtl\n")
    count = 0

    def box(low, high, material, left=None, right=None):
        # all walls are boxes, so that no light comes through where they meet
        nonlocal count
        for i in range(8):
            f.write("v " + " ".join(f"{(high if i >> axis & 1 else low)[axis]:.3f}" for axis in range(3)) + "\n")
        for name, face in ((left, "1 5 7 3"), (right, "2 4 8 6"), (None, "1 2 6 5"), (None, "3 7 8 4"), (None, "1 3 4 2"), (None, "5 6 8 7")):
            f.write(f"usemtl {name or material}\nf " + " ".join(str(count + int(k)) for k in face.split()) + "\n")
        count += 8

    # it reaches from -x to x, from 0 to y and from -z to z
    x, y, z, wall = 1.1, 1.6, 1.0, 0.12
    box((-x - wall, -wall, -z - wall), (x + wall, 0, z), "floor")
    box((-x - wall, 0, -z - wall), (-x, y, z), "white", right="red")
    box((x, 0, -z - wall), (x + wall, y, z), "white", left="blue")
    box((-x, 0, -z - wall), (x, y, -z), "white")
    hole = (-0.35, -0.55, 0.45, 0.35)
    box((-x - wall, y, -z - wall), (hole[0], y + wall, z), "white")
    box((hole[2], y, -z - wall), (x + wall, y + wall, z), "white")
    box((hole[0], y, -z - wall), (hole[2], y + wall, hole[1]), "white")
    box((hole[0], y, hole[3]), (hole[2], y + wall, z), "white")

    box((0.25, 0, -0.65), (0.75, 0.8, -0.15), "white")
    f.write("usemtl white\n")
    sphere(f, (-0.45, 0.32, 0.1), 0.32, count)


def hue_pixel(x, y, width=256):
    """all colors in a row, as strong as they can be"""
    color = rainbow(x / width)
    return tuple(round(255 * (c / max(color)) ** 1.6) for c in color)


def neon_knot(f, N=400, M=32):
    directory = os.path.dirname(f.name)
    write_png(os.path.join(directory, "hues.png"), 256, 4, hue_pixel)
    with open(os.path.join(directory, "neon_knot.mtl"), "w") as m:
        m.write("# made by gen_test_models.py\nnewmtl neon\nKd 0 0 0\nPr 0.4\nKe 8 8 8\nmap_Ke hues.png\nnewmtl white\nKd 0.85 0.85 0.85\nPr 0.6\n")

    f.write("# a knot that glows, and white spheres around it\nmtllib neon_knot.mtl\nusemtl neon\n")
    rings = list(knot_rings(N, M, r=0.16))
    low = min(y for ring in rings for _, y, _ in ring)  # it stands on the ground
    for ring in rings:
        for x, y, z in ring:
            f.write(f"v {x:.5f} {y - low:.5f} {z:.5f}\n")
    for i in range(N + 1):
        f.write(f"vt {i / N:.5f} 0.5\n")
    for i in range(N):
        for j in range(M):
            a, d = i * M + j + 1, i * M + (j + 1) % M + 1
            b, c = (i + 1) % N * M + j + 1, (i + 1) % N * M + (j + 1) % M + 1
            f.write(f"f {a}/{i + 1} {d}/{i + 1} {c}/{i + 2} {b}/{i + 2}\n")

    f.write("usemtl white\n")
    count = N * M
    for x, z, r in ((-3.4, -2.0, 0.9), (3.3, -1.6, 0.7), (-1.9, 1.7, 0.35), (1.7, 1.9, 0.35)):
        count = sphere(f, (x, r, z), r, count)


def glass_balls(f, count=8, r=0.5):
    with open(os.path.join(os.path.dirname(f.name), "glass_balls.mtl"), "w") as m:
        m.write("# made by gen_test_models.py\nnewmtl lamp\nKd 0 0 0\nPr 0.5\nKe 14 10 5\nnewmtl gold\nKd 1 0.889 0.614\nPm 1\nPr 0.15\n")
        for i in range(count):
            color = rainbow(i / count)
            m.write(f"newmtl glass_{i}\nKd " + " ".join(f"{(c / max(color)) ** 1.6:.3f}" for c in color) + "\nPr 0.05\nd 0.3\n")

    f.write("# a circle of glass balls that cut through each other, with a lamp or a golden ball in each\nmtllib glass_balls.mtl\n")
    vertices = 0
    for i in range(count):
        a = 2 * math.pi * i / count
        center = (math.sin(a), r, math.cos(a))
        f.write(f"usemtl glass_{i}\n")
        vertices = sphere(f, center, r, vertices)
        f.write("usemtl gold\n" if i % 2 else "usemtl lamp\n")
        vertices = sphere(f, center, 0.2 if i % 2 else 0.12, vertices)


MODELS = {
    "torus.obj": torus,
    "cube.obj": cube,
    "knot_100k.obj": lambda f: knot(f, 800, 64),
    "knot_400k.obj": lambda f: knot(f, 1600, 128),
    "textured_torus.obj": textured_torus,
    "checker_plane.obj": checker_plane,
    "bumpy_torus.obj": bumpy_torus,
    "lattice_torus.obj": lattice_torus,
    "material_spheres.obj": material_spheres,
    "room.obj": room,
    "neon_knot.obj": neon_knot,
    "glass_balls.obj": glass_balls,
}


def main():
    if len(sys.argv) < 2:
        print(__doc__.strip())
        return 1

    for path in sys.argv[1:]:
        name = os.path.basename(path)
        if name not in MODELS:
            print(f"[ERROR] unknown model {name}, known: {', '.join(MODELS)}")
            return 1

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # newline="" so the cube keeps its CRLF line endings
        with open(path, "w", newline="") as f:
            MODELS[name](f)
        print(f"[info] generated {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
