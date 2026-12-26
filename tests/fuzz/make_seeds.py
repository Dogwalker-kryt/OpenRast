#!/usr/bin/env python3
"""
Writes the starting inputs of the fuzzers from the test data, in the formats the targets expect:

  seeds/image/  one byte for the decoder (0 png, 1 jpeg, 2 tga, 3 pnm, 4 hdr, 5 webp), then the file
  seeds/model/  a flag byte, the obj text, a NUL byte, the mtl text
  seeds/gltf/   a flag byte, then a .gltf or .glb file made here: every kind of accessor, node, material and movement

usage: python3 tests/fuzz/make_seeds.py <out_dir>
"""

import base64
import glob
import json
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "seeds")

DECODER = {".png": 0, ".jpg": 1, ".tga": 2, ".ppm": 3, ".pgm": 3, ".webp": 5}

SMALL_MODELS = [
    b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    b"mtllib m.mtl\nv 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nv 1 1 1\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\n"
    b"usemtl a\nf 1/1/1 2/2/1 3/3/1 4/1/1\nusemtl b\nf -1 -2 -3\nf 1//1 3//1 4//1\n",
    b"v 0 0 3e38\nv 1 -3e38 0\nv 3e38 1 0\nv 0 0 -0.001\nf 1 2 3 4\nf 4 3 2\n",
]
SMALL_MTL = (b"newmtl a\nKd 1 0 0\nmap_Kd -s 2 2 1 -o 0.5 0 0 x.png\nbump -bm 2.5 h.png\nmap_d -imfchan r -s 0.4 1 1 x.png\n"
             b"Pr 0.4\nPm 1\nKe 0.5 0 2\nmap_Ke x.png\n"
             b"newmtl b\nKd 0.2 1 1\nnorm n.png\nKs 0.5 0.5 0.5\nNs 30\nillum 3\nKa 1 1 1\nmap_Pr -imfchan g x.png\nmap_Pm x.png\n")
SEE_THROUGH_MTL = (b"newmtl a\nKd 1 0 0\nd 0.4\nPr 0.1\nKe 3 0 9\n"
                   b"newmtl b\nKd 0.2 1 1\nTr 0.1\nmap_d x.png\nnorm n.png\n")


HDR_HEADER = b"#?RADIANCE\n# made by hand\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=1.0\n\n"
HDR_PICTURES = [
    # whole pixels, the last one with a run of the pixel before it
    HDR_HEADER + b"-Y 2 +X 3\n" + bytes([128, 64, 32, 129, 0, 0, 0, 0, 255, 255, 255, 140]) + bytes([9, 8, 7, 120, 1, 1, 1, 2]),
    # rows where every channel has runs of its own
    HDR_HEADER + b"-Y 2 +X 8\n" + (bytes([2, 2, 0, 8]) + bytes([136, 200]) + bytes([8, 1, 2, 3, 4, 5, 6, 7, 8]) +
                                   bytes([130, 7, 6, 1, 2, 3, 4, 5, 6]) + bytes([136, 130])) * 2,
    HDR_HEADER.replace(b"\n", b"\r\n") + b"+Y 1 -X 2\r\n" + bytes([1, 2, 3, 128, 4, 5, 6, 127]),
]


def rgba_png(width, height, pixels):
    """a png with an alpha channel, pixels are (r, g, b, a)"""
    rows = b"".join(b"\0" + bytes(c for p in pixels[y * width:(y + 1) * width] for c in p) for y in range(height))

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) +
            chunk(b"IEND", b""))


class Gltf:
    """a glTF document with one buffer, written as .gltf with a data uri or as .glb"""

    def __init__(self):
        self.bin = bytearray()
        self.doc = {"asset": {"version": "2.0"}}

    def add(self, key, item):
        self.doc.setdefault(key, []).append(item)
        return len(self.doc[key]) - 1

    def view(self, data, stride=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if stride:
            view["byteStride"] = stride
        self.bin += data
        return self.add("bufferViews", view)

    def accessor(self, fmt, values, component, count, type_, stride=None, **more):
        return self.add("accessors", dict(bufferView=self.view(struct.pack("<" + fmt * len(values), *values), stride),
                                          componentType=component, count=count, type=type_, **more))

    def gltf(self):
        doc = dict(self.doc, buffers=[{"byteLength": len(self.bin),
                                       "uri": "data:application/octet-stream;base64," + base64.b64encode(self.bin).decode()}])
        return json.dumps(doc).encode()

    def glb(self):
        text = json.dumps(dict(self.doc, buffers=[{"byteLength": len(self.bin)}])).encode()
        text += b" " * (-len(text) % 4)
        chunk = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        return (struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(chunk)) + struct.pack("<II", len(text), 0x4E4F534A) + text +
                struct.pack("<II", len(chunk), 0x004E4942) + chunk)


def gltf_seeds(png):
    """small glTF files that between them use every part of the loader"""
    files = []
    triangle = [0, 0, 0, 1, 0, 0, 0, 1, 0]

    g = Gltf()
    g.add("meshes", {"primitives": [{"attributes": {"POSITION": g.accessor("f", triangle, 5126, 3, "VEC3")}}]})
    g.add("nodes", {"mesh": 0})
    g.add("scenes", {"nodes": [0]})
    files += [g.gltf(), g.glb()]

    # interleaved positions and normals, texture coordinates, colors, 16 bit indices, a textured material
    g = Gltf()
    quad = [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1]
    view = g.view(struct.pack("<24f", *quad), 24)
    position = g.add("accessors", {"bufferView": view, "componentType": 5126, "count": 4, "type": "VEC3"})
    normal = g.add("accessors", {"bufferView": view, "byteOffset": 12, "componentType": 5126, "count": 4, "type": "VEC3"})
    texcoord = g.accessor("f", [0, 1, 1, 1, 1, 0, 0, 0], 5126, 4, "VEC2")
    color = g.accessor("B", [255, 0, 0, 255] * 4, 5121, 4, "VEC4", normalized=True)
    indices = g.accessor("H", [0, 1, 2, 0, 2, 3], 5123, 6, "SCALAR")
    g.add("images", {"bufferView": g.view(png), "mimeType": "image/png"})
    g.add("textures", {"source": 0})
    g.add("materials", {"name": "tiles", "pbrMetallicRoughness": {"baseColorFactor": [1, 0.5, 0.25, 1], "baseColorTexture": {
        "index": 0, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0], "rotation": 0.4, "scale": [2, 2]}}}},
        "normalTexture": {"index": 0, "scale": 0.5}, "alphaMode": "MASK", "alphaCutoff": 0.3})
    g.add("meshes", {"primitives": [{"attributes": {"POSITION": position, "NORMAL": normal, "TEXCOORD_0": texcoord, "COLOR_0": color},
                                     "indices": indices, "material": 0}]})
    g.add("nodes", {"mesh": 0, "rotation": [0, 0.3826834, 0, 0.9238795]})
    g.add("scenes", {"nodes": [0]})
    g.doc["extensionsUsed"] = g.doc["extensionsRequired"] = ["KHR_texture_transform"]
    files += [g.glb(), g.gltf()]

    # sparse accessors, one without a buffer view, strips, fans and points
    g = Gltf()
    sparse = {"count": 1, "indices": {"bufferView": g.view(struct.pack("<B", 2)), "componentType": 5121},
              "values": {"bufferView": g.view(struct.pack("<3f", 5, 5, 5))}}
    base = g.accessor("f", triangle, 5126, 3, "VEC3", sparse=sparse)
    zeros = g.add("accessors", {"componentType": 5126, "count": 3, "type": "VEC3", "sparse": {
        "count": 2, "indices": {"bufferView": g.view(struct.pack("<2H", 0, 2)), "componentType": 5123},
        "values": {"bufferView": g.view(struct.pack("<6f", 1, 2, 3, 4, 5, 6))}}})
    strip = g.accessor("f", [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 2, 0, 0], 5126, 5, "VEC3")
    g.add("meshes", {"primitives": [{"attributes": {"POSITION": base}}, {"attributes": {"POSITION": zeros}},
                                    {"attributes": {"POSITION": strip}, "mode": 5}, {"attributes": {"POSITION": strip}, "mode": 6},
                                    {"attributes": {"POSITION": strip}, "mode": 0}]})
    files += [g.gltf()]

    # a node tree: a matrix, a mirroring scale, children, the second scene, instances
    g = Gltf()
    position = g.accessor("f", triangle, 5126, 3, "VEC3")
    normal = g.accessor("f", [0, 0, 1] * 3, 5126, 3, "VEC3")
    g.add("meshes", {"primitives": [{"attributes": {"POSITION": position, "NORMAL": normal}}]})
    translations = g.accessor("f", [0, 0, 0, 2, 0, 0, 0, 2, 0], 5126, 3, "VEC3")
    rotations = g.accessor("h", [0, 0, 0, 32767, 0, 0, 23170, 23170, 0, 23170, 0, 23170], 5122, 3, "VEC4", normalized=True)
    for node in ({"children": [1, 2], "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0, 1]}, {"mesh": 0, "scale": [-1, 1, 1]},
                 {"mesh": 0, "translation": [0, 0, 1], "extensions": {"EXT_mesh_gpu_instancing": {
                     "attributes": {"TRANSLATION": translations, "ROTATION": rotations}}}}):
        g.add("nodes", node)
    g.doc["scenes"] = [{"nodes": [2]}, {"nodes": [0]}]
    g.doc["scene"] = 1
    g.doc["extensionsUsed"] = ["EXT_mesh_gpu_instancing"]
    files += [g.gltf(), g.glb()]

    # KHR_mesh_quantization: 16 bit positions scaled by the node, normalized 8 bit normals and texture coordinates
    g = Gltf()
    position = g.accessor("h", [0, 0, 0, 0, 100, 0, 0, 0, 0, 100, 0, 0], 5122, 3, "VEC3", stride=8)
    normal = g.accessor("b", [0, 0, 127, 0] * 3, 5120, 3, "VEC3", stride=4, normalized=True)
    texcoord = g.accessor("B", [0, 0, 255, 0, 0, 255], 5121, 3, "VEC2", normalized=True)
    g.add("materials", {"extensions": {"KHR_materials_pbrSpecularGlossiness": {"diffuseFactor": [0.2, 0.4, 0.8, 1]}}, "alphaMode": "BLEND"})
    g.add("meshes", {"primitives": [{"attributes": {"POSITION": position, "NORMAL": normal, "TEXCOORD_0": texcoord}, "material": 0}]})
    g.add("nodes", {"mesh": 0, "scale": [0.01, 0.01, 0.01]})
    g.doc["extensionsUsed"] = g.doc["extensionsRequired"] = ["KHR_mesh_quantization", "KHR_materials_pbrSpecularGlossiness"]
    files += [g.gltf()]

    # panes behind each other: with one alpha, with alphas of its vertices, and with an image that fades
    g = Gltf()
    texcoord = g.accessor("f", [0, 0, 1, 0, 0, 1], 5126, 3, "VEC2")
    colors = g.accessor("B", [255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0], 5121, 3, "VEC4", normalized=True)
    fading = rgba_png(3, 1, [(200, 100, 50, 255), (100, 200, 50, 120), (50, 100, 200, 0)])
    g.add("textures", {"source": g.add("images", {"bufferView": g.view(fading), "mimeType": "image/png"})})
    g.add("materials", {"pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.9, 1, 0.3], "roughnessFactor": 0.1}, "alphaMode": "BLEND", "doubleSided": True})
    g.add("materials", {"alphaMode": "BLEND", "emissiveFactor": [1, 1, 1], "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 9}}})
    g.add("materials", {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "alphaMode": "BLEND", "extensions": {"KHR_materials_unlit": {}}})
    panes = []
    for i in range(12):
        z = i % 5 * 0.2
        position = g.accessor("f", [0, 0, z, 1, 0, z + 0.3, 0, 1, z], 5126, 3, "VEC3")
        panes.append({"attributes": {"POSITION": position, "TEXCOORD_0": texcoord, "COLOR_0": colors}, "material": i % 3})
    g.add("meshes", {"primitives": panes})
    g.add("nodes", {"mesh": 0})
    g.add("scenes", {"nodes": [0]})
    g.doc["extensionsUsed"] = ["KHR_materials_emissive_strength", "KHR_materials_unlit"]
    files += [g.glb()]

    # every map a material can have, in images of different sizes: metallic and roughness, specular and glossiness, and
    # triangles without a material
    g = Gltf()
    position = g.accessor("f", triangle, 5126, 3, "VEC3")
    texcoord = g.accessor("f", [0, 0, 1, 0, 0, 1], 5126, 3, "VEC2")
    for image in (png, rgba_png(2, 2, [(10, 20, 30, 40), (255, 192, 64, 200), (0, 0, 0, 0), (255, 255, 255, 255)]), rgba_png(1, 3, [(128, 64, 32, 255)] * 3)):
        g.add("textures", {"source": g.add("images", {"bufferView": g.view(image), "mimeType": "image/png"})})
    g.add("materials", {"pbrMetallicRoughness": {"metallicFactor": 0.5, "roughnessFactor": 0.25, "metallicRoughnessTexture": {"index": 1}},
                        "occlusionTexture": {"index": 2, "strength": 0.5}, "emissiveFactor": [1, 0.5, 0], "emissiveTexture": {"index": 0},
                        "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 5}}})
    g.add("materials", {"extensions": {"KHR_materials_pbrSpecularGlossiness": {
        "diffuseFactor": [0.2, 0.4, 0.8, 1], "diffuseTexture": {"index": 2}, "specularFactor": [1, 0.5, 0.5], "glossinessFactor": 0.75,
        "specularGlossinessTexture": {"index": 1}}}, "occlusionTexture": {"index": 1}})
    attributes = {"POSITION": position, "TEXCOORD_0": texcoord}
    g.add("meshes", {"primitives": [{"attributes": attributes, "material": 0}, {"attributes": attributes, "material": 1}, {"attributes": attributes}]})
    files += [g.glb()]
    return files + moving_seeds(png)


def moving_seeds(png):
    """files with skins, morph targets and animations"""
    files = []

    # a strip with two bones and two morph targets, one of them sparse. two clips with every kind of curve and channel
    g = Gltf()
    position = g.accessor("f", [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 2, 0, 1, 2, 0], 5126, 6, "VEC3")
    normal = g.accessor("f", [0, 0, 1] * 6, 5126, 6, "VEC3")
    joints = g.accessor("B", [0, 0, 0, 0] * 2 + [0, 1, 0, 0] * 2 + [1, 0, 0, 0] * 2, 5121, 6, "VEC4")
    weights = g.accessor("f", [1, 0, 0, 0] * 2 + [0.5, 0.5, 0, 0] * 2 + [1, 0, 0, 0] * 2, 5126, 6, "VEC4")
    indices = g.accessor("H", [0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4], 5123, 12, "SCALAR")
    bulge = g.accessor("f", [0, 0, 0.5] * 6, 5126, 6, "VEC3")
    tip = g.add("accessors", {"componentType": 5126, "count": 6, "type": "VEC3", "sparse": {
        "count": 1, "indices": {"bufferView": g.view(struct.pack("<H", 5)), "componentType": 5123},
        "values": {"bufferView": g.view(struct.pack("<3f", 1, 1, 1))}}})
    g.add("meshes", {"weights": [0.5, 0], "primitives": [{"attributes": {"POSITION": position, "NORMAL": normal, "JOINTS_0": joints, "WEIGHTS_0": weights},
                                                          "indices": indices, "targets": [{"POSITION": bulge, "NORMAL": bulge}, {"POSITION": tip}]}]})
    g.add("nodes", {"mesh": 0, "skin": 0})
    g.add("nodes", {"name": "lower", "children": [2]})
    g.add("nodes", {"name": "upper", "translation": [0, 1, 0]})
    g.add("scenes", {"nodes": [0, 1]})
    unmoved = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    g.add("skins", {"joints": [1, 2], "skeleton": 1, "inverseBindMatrices": g.accessor("f", unmoved + [0, 0, 0, 1] + unmoved + [0, -1, 0, 1], 5126, 2, "MAT4")})
    times = g.accessor("f", [0, 0.5, 1], 5126, 3, "SCALAR")
    turns = g.accessor("h", [0, 0, 0, 32767, 0, 0, 23170, 23170, 0, 0, 0, -32767], 5122, 3, "VEC4", normalized=True)
    moves = g.accessor("f", [0, 1, 0, 0, 2, 0, 0, 1, 1], 5126, 3, "VEC3")
    curve = g.accessor("f", [0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0, -1, 0, 0, 1, 1, 1, 0, 0, 0], 5126, 9, "VEC3")
    amounts = g.accessor("B", [0, 255, 128, 0, 255, 255], 5121, 6, "SCALAR", normalized=True)
    g.add("animations", {"name": "bend", "samplers": [{"input": times, "output": turns}, {"input": times, "output": amounts, "interpolation": "LINEAR"}],
                         "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}, {"sampler": 1, "target": {"node": 0, "path": "weights"}}]})
    g.add("animations", {"samplers": [{"input": times, "output": moves, "interpolation": "STEP"}, {"input": times, "output": curve, "interpolation": "CUBICSPLINE"}],
                         "channels": [{"sampler": 0, "target": {"node": 2, "path": "translation"}}, {"sampler": 1, "target": {"node": 1, "path": "scale"}}]})
    files += [g.gltf(), g.glb()]

    # moving nodes: one that mirrors, with a normal map and without normals, instances, and see-through parts between the solid ones
    g = Gltf()
    position = g.accessor("f", [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0.5], 5126, 4, "VEC3")
    texcoord = g.accessor("f", [0, 0, 1, 0, 0, 1, 1, 1], 5126, 4, "VEC2")
    indices = g.accessor("B", [0, 1, 2, 2, 1, 3], 5121, 6, "SCALAR")
    g.add("images", {"bufferView": g.view(png), "mimeType": "image/png"})
    g.add("textures", {"source": 0})
    g.add("materials", {"alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.5]}})
    g.add("materials", {"normalTexture": {"index": 0}, "doubleSided": True})
    attributes = {"POSITION": position, "TEXCOORD_0": texcoord}
    g.add("meshes", {"primitives": [{"attributes": attributes, "indices": indices, "material": 0},
                                    {"attributes": attributes, "indices": indices, "material": 1, "targets": [{"POSITION": position}]}]})
    places = g.accessor("f", [0, 0, 0, 0, 0, 2], 5126, 2, "VEC3")
    g.add("nodes", {"mesh": 0, "children": [1]})
    g.add("nodes", {"mesh": 0, "scale": [-1, 1, 1], "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": places}}}})
    g.add("scenes", {"nodes": [0]})
    times = g.accessor("f", [0.25, 1], 5126, 2, "SCALAR")
    sizes = g.accessor("f", [1, 1, 1, 1, -1, 0], 5126, 2, "VEC3")
    g.add("animations", {"samplers": [{"input": times, "output": sizes}, {"input": times, "output": times}],
                         "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}}, {"sampler": 1, "target": {"node": 1, "path": "weights"}}]})
    files += [g.glb()]
    return files


def main():
    os.makedirs(os.path.join(OUT, "image"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "model"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "gltf"), exist_ok=True)

    images = 0
    for path in sorted(glob.glob(os.path.join(DATA, "**", "*"), recursive=True)):
        decoder = DECODER.get(os.path.splitext(path)[1].lower())
        if decoder is None:
            continue
        with open(path, "rb") as f:
            data = f.read()
        with open(os.path.join(OUT, "image", "%03d" % images), "wb") as f:
            f.write(bytes([decoder]) + data)
        images += 1
    for data in HDR_PICTURES:
        with open(os.path.join(OUT, "image", "%03d" % images), "wb") as f:
            f.write(bytes([4]) + data)
        images += 1

    models = 0
    mtl = b"\n".join(open(p, "rb").read() for p in sorted(glob.glob(os.path.join(DATA, "**", "*.mtl"), recursive=True)))
    inputs = [(open(p, "rb").read(), mtl) for p in sorted(glob.glob(os.path.join(DATA, "**", "*.obj"), recursive=True))]
    inputs += [(m, small) for small in (SMALL_MTL, SEE_THROUGH_MTL) for m in SMALL_MODELS]
    for obj, mtl_text in inputs:
        for flags in (0x00, 0x23, 0x5A, 0x81, 0xFF, 0x16, 0x87):  # 0x5A, 0x16 and 0x87 with shadows
            with open(os.path.join(OUT, "model", "%03d" % models), "wb") as f:
                f.write(bytes([flags]) + obj + b"\0" + mtl_text)
            models += 1

    gltfs = 0
    with open(os.path.join(DATA, "images", "tiny_2x1_n.png"), "rb") as f:
        png = f.read()
    for gltf in gltf_seeds(png):
        for flags in (0x00, 0x5A, 0x81, 0x16, 0x5B, 0x07):  # the last two with SHADE_PBR
            with open(os.path.join(OUT, "gltf", "%03d" % gltfs), "wb") as f:
                f.write(bytes([flags]) + gltf)
            gltfs += 1

    print("wrote %d image, %d model and %d glTF seeds to %s" % (images, models, gltfs, os.path.normpath(OUT)))


if __name__ == "__main__":
    main()
