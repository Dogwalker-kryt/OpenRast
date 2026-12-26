# OpenRast

**A 3D renderer that runs entirely on the CPU. C++17 and AVX2, no GPU, no libraries.**

[![CI](https://github.com/Dogwalker-kryt/OpenRast/actions/workflows/ci.yml/badge.svg)](https://github.com/Dogwalker-kryt/OpenRast/actions/workflows/ci.yml)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](#build-requirements)

<p align="center">
  <img src="docs/media/sea.webp" width="800" alt="Four jellyfish swim in the deep sea. Their bells of clear glass open and close, blue canals and orange rings glow inside them, and long tentacles with glowing dots follow every stroke in slow waves">
  <br>
  <sub>A glTF file with 720 bones that move 167,000 triangles of glass and light. OpenRast plays it with soft shadows at 45 frames per second, 1200 × 600 with smooth edges on 4 cores of a cloud VM.</sub>
</p>

OpenRast turns 3D models into pictures without a graphics card. It loads Wavefront OBJ and glTF 2.0 files and shows them in a window or writes them into a PNG or WebP, with physically based materials, shadows, light that goes from surface to surface and a computed sky. It is a program and a C++ library, and everything in it is written from scratch: the rasterizer, the file formats, the image decoders, the sky. Only the window comes from GTK4.

- **Fast**: 8 pixels at a time with AVX2, on all cores. A model of 409,600 triangles runs at 200 frames per second in Full HD on 4 cores of a cloud VM, and at 70 in 1200 × 600 with physically based materials, a sky, shadows and anti-aliasing. On big models it is several times as fast as [Mesa's llvmpipe](#compared-with-mesa-llvmpipe), the CPU renderer Linux falls back to without a GPU.
- **Exact**: no gaps between triangles, no pixel drawn twice, and the same picture to the last bit with any number of threads.
- **Lit like the real world**: metal and plastic, polished or dull, lit from all around by a photo studio, a sky with the sun at any height or a panorama photo, with soft shadows, bounced light and glowing lamps.
- **Moves**: plays the animations of glTF files, with bones, morph targets and parts that turn.
- **Reads real files**: OBJ with MTL materials, glTF 2.0 as `.gltf` and `.glb`, and PNG, JPEG, WebP, TGA, PNM and `.hdr` images.
- **Easy to build in**: one header, one static library, with CMake, `find_package` or pkg-config.
- **Tested**: more than 20,000 checks, three fuzzers, and Clang's and GCC's sanitizers on every push.

> **Status: work in progress.** This is an experimental learning project, not a complete 3D engine or a stable library. Interfaces and features may change.

> **Formerly DwRast.** Until December 2026 the project was called DwRast and the repository `Dwrast-Rasterizer`; links to the old address are redirected here. Older commits and pull requests still use the old name; the executable was `dwrast_rasterizer`, the namespace `dwrast::` and the CMake options started with `DWRAST_`.

## Quick start

On Linux with a CPU that has AVX2 (nearly all since 2013). On Debian or Ubuntu:

```sh
sudo apt install build-essential cmake ninja-build pkg-config libgtk-4-dev
git clone https://github.com/Dogwalker-kryt/OpenRast.git
cd OpenRast
make            # builds build/openrast
make models     # writes some test models into models/
```

Open the jellyfish from the picture above in a window. Drag to turn them, scroll to get closer, `k` stops them:

```sh
build/openrast models/jellyfish.glb -env models/deep_sea.hdr -glow 0.35 -msaa 4 -zoom 0.5
```

Or write a picture, here of your own model in the evening sun:

```sh
build/openrast your_model.glb -sun 12 -shadows -floor -msaa 4 -w 1920 -h 1080 -png picture.png
```

[Run](#run) lists all keys and options, [Use as a library](#use-as-a-library) shows the same in C++.

## Gallery

All of these are OpenRast's own pixels, at up to twice the size they are shown at. `make media` renders them again.

**Neon** (`-sun -9 -envturn 180 -shadows -floor`). The knot is the only lamp here, next to what is left of a sunset: its light goes from surface to surface and shines onto the picture around it.

<p align="center"><img src="docs/media/neon.webp" width="720" alt="A knot made of a glowing tube in all colors stands on a dark plain some time after sunset. It lights the ground around it and four white spheres in the colors that are close to them, while the camera swings from side to side"></p>

**Sky** (`-sun 40` to `-sun -4`, with `-shadows -floor -exposure 0.7`). The sky is computed, not painted: how air, haze and ozone scatter the light of the sun on its way through them. The lower the sun, the longer that way and the more blue gets lost on it. The torus is closed, its holes are in the texture (`map_d` in MTL files, `alphaMode` `MASK` in glTF), and the sun shines through them.

<p align="center"><img src="docs/media/sky.webp" width="800" alt="A brass torus full of round holes on a plain under a clear sky. The sun sinks behind it, the sky turns from blue to orange and pink, and the dotted shadow of the torus stretches toward the viewer, then everything runs backwards"></p>

**Light from surface to surface**. A day in a room with white, red and blue walls and a hole in its roof, without and with `-softshadows` and `-bounces`: the sun lights a patch of the floor, the floor lights the walls, and those color each other, the ball and the shadows. Corners get darker, because less light finds its way there.

<p align="center"><img src="docs/media/room.webp" width="856" alt="Two pictures of the same room side by side, a patch of sunlight moves over the floor and the walls. On the left everything in the shadow has the same flat gray, on the right the walls glow red and blue onto the ball, the box and the floor, and the corners are dark"></p>

**Glass** (`-sun -6 -envturn 180 -shadows -floor`). A circle of glass balls after sunset, with a lamp or a golden ball in each. They cut through each other, so there is no right order to draw them in. Instead every pixel collects all the surfaces that can be seen there, and mixes their light from the farthest to the nearest.

<p align="center"><img src="docs/media/glass.webp" width="800" alt="Eight big glass balls in all colors stand in a circle on a dark plain and overlap. Lamps and golden balls shine through them, and through several of them behind each other, while the camera goes around from the glowing horizon to the dark side of the sky"></p>

**Right on this page** (`-background transparent -turntable -webp balls.webp`, with `-shadows -floor`). The same balls without a background: this page shines through the glass, light or dark, and their shadows and their glow lie on it. OpenRast writes the whole turn into one animated picture, which goes on and on without a jump.

<p align="center"><img src="docs/media/page.webp" width="608" alt="The glass balls with lamps and golden balls in them turn right on the page, without a background. The page shines through them, and they throw their shadows onto it"></p>

**409,600 triangles** (`-sun 17 -roughness 0.15 -shadows -floor`) at 70 frames per second, 1200 × 600 on the same 4 cores: a knot of polished plastic in all colors, while the camera goes around it.

<p align="center"><img src="docs/media/knot.webp" width="800" alt="A shiny knot in all colors stands on a plain under an evening sky and throws a long shadow, while the camera circles around it from the blue side of the sky to the sun and back"></p>

**Panorama photos** (`-env photo.hdr -shadows -floor`). The light, the reflections and the ground come from a photo of Venice. OpenRast finds the sun in it, takes it out and lets it shine as a light instead, so its shadows lie the same way as the real ones.

<p align="center"><img src="docs/media/panorama.webp" width="824" alt="Two pictures of a sunny square at a canal: on the left rows of gold, copper and blue plastic spheres, the polished ones mirror the houses, on the right a brass torus full of holes. Both throw their shadows onto the pavement of the photo"></p>

<p align="center"><sub>The panorama is <a href="https://polyhaven.com/a/san_giuseppe_bridge">San Giuseppe Bridge</a> from Poly Haven (<a href="https://polyhaven.com/license">CC0</a>).</sub></p>

**Materials** (`-shade pbr`). Gold, copper and blue plastic in the built-in photo studio, from polished on the left to dull on the right. Metals mirror their surroundings in their own color and have no other. Plastic scatters light in its color and mirrors a little of it in white.

<p align="center"><img src="docs/media/materials.webp" width="824" alt="Three rows of six spheres: gold, copper and blue plastic. The left ones mirror the lamps of a studio sharply, toward the right the reflections blur and vanish"></p>

**From a picture on a torus to tiles and steel** (`-normalmaps off|on`, `-shade smooth|pbr`). The torus is smooth, the tiles and rivets are only drawn on it. Normal maps tilt the surface for every pixel, so that it catches the light like a real relief. But the highlight is still the same everywhere, so everything looks like paint. With pbr shading the material makes the difference: `Pr 0.25` in the MTL file for the glazed tiles, `Pm 1` and `Pr 0.3` for the steel.

<p align="center"><img src="docs/media/pbr.webp" width="846" alt="Three copies of a turning torus, one half terracotta tiles, the other studded steel. The left one is smooth with a picture on it, in the middle the tiles have beveled edges and the rivets bulge out, on the right the tiles shine like glaze and the steel mirrors the light and dark parts of a room"></p>

**Shading modes** (`-shade flat|smooth|normals|pbr`, keys `1` to `4`): one color per face, Blinn-Phong for every pixel, the normals as colors, and physically based, here with `-roughness 0.2`.

<p align="center"><img src="docs/media/shading.webp" width="861" alt="The same torus turning, drawn with flat, smooth, normals and pbr shading side by side"></p>

**Texture filters** (`-filter nearest|bilinear|trilinear|anisotropic`, key `t`), not scaled. Far away many texels fall into one pixel. Nearest and bilinear pick a few of them, and the checkers turn into moiré. Trilinear reads a smaller mip level, where they are averaged already, but blurs them sideways too. Anisotropic takes several samples along the long, thin strip a pixel covers there, and keeps them.

<p align="center"><img src="docs/media/filtering.png" alt="A checkerboard plane with nearest, bilinear, trilinear and anisotropic filtering; the first two show moiré in the distance, trilinear blurs it to gray, anisotropic keeps the checkers sharp much farther"></p>

**Anti-aliasing** (`-msaa 4`, key `a`), every pixel three times as large. Without it a pixel takes the color of whatever covers its center, with it that of 4 samples, so edges get the shades in between.

<p align="center"><img src="docs/media/msaa.png" alt="A close-up of crossing tubes of the knot, on the left with stair-stepped edges, on the right with smooth edges from 4x MSAA"></p>

## Features

### Drawing

- Edge-function rasterization, 8 pixels at a time with AVX2/FMA, perspective-correct interpolation of normals, vertex colors and texture coordinates, and a depth buffer
- **Watertight**: vertices are snapped to 1/16 pixel and edge functions are computed exactly (float for triangles up to 255 px, double above), together with the top-left fill rule. Triangles sharing an edge or vertex never leave a gap or draw a pixel twice.
- **4× MSAA** (`-msaa 4`): coverage and depth for 4 samples per pixel, each as exact and watertight as a pixel center without it, shaded once per pixel. Tiles nothing is drawn into cost nothing extra.
- **Multithreaded**: the screen is split into 32 or 64 px tiles; threads first sort ranges of triangles into the tiles they touch, then draw whole tiles. Each one keeps its part of the picture from frame to frame, so the pixels are still in its cache. The image is bit-for-bit the same as single-threaded. Small meshes drawn one call each, like the objects of a scene, stay cheap: such a call skips the empty tiles and doesn't wake the other threads.
- **Culling that can't go wrong** (`-cull auto`, the default): loading a model finds out which of its connected pieces are closed. Seen from outside their back faces are always hidden, so they are left out, about half of all triangles; from inside, or when the near plane cuts a model open, everything is drawn. One-sided glTF materials only show their front. `-cull on` leaves out every back face, `-cull off` none.
- Clipping in clip space against the near plane and a guard band; triangles fully outside the view are rejected early

### Light and materials

- **Physically based shading** (`-shade pbr`): a material is a color, how metallic and how rough it is. Surfaces consist of tiny mirrors (GGX microfacets, with the light that bounces between them) and are lit from all around, by a built-in photo studio, a computed sky or any Radiance `.hdr` panorama (`-env`), which polished ones mirror; directional lights and their shadow come on top. It works in linear light, with `-exposure` and tone mapping at the end. Of glTF materials it uses the metallic, roughness, occlusion and emissive values with their textures. MTL files can say it with `Pm`, `Pr` and `Ke` and their maps, otherwise the roughness comes from their highlight (`Ks`, `Ns`).
- **Soft shadows and bounced light**: with `-shade pbr` it gets darker where the light from all around doesn't get to, in folds, between the parts of a model and on the ground below it. What is in its way gives light of its own color instead, so a red wall makes the white one next to it and the ground in front of it reddish, and glowing surfaces are lamps. OpenRast looks at the model from 128 directions, more of them where more light comes from, and follows the light from surface to surface 4 times (`-softshadows`, `-bounces`). That takes a fraction of a second when the light or the model has changed, spread over several pictures in the viewer, and then holds for every camera. A model that moves gets quicker ones for every picture, in 2 to 15 ms on 4 cores: from 32 directions, and with a guess of how much light surfaces give each other. When it stops the fine ones take over.
- **Sky, sun and backgrounds**: `-env sky` computes a clear sky with the sun at any height (`-sun`), from noon to a sunset and the dusk after it: how air, haze and ozone scatter and swallow its light on the way around a round earth, and what gets scattered more than once. Its sun is a light that casts shadows. In a panorama the sun is found and becomes such a light too. `-background` shows the environment behind the model, sharp or blurred, and with `-floor` the model stands on its ground and throws its shadow there, in a photo as well.
- **Pictures for any page**: `-background transparent` writes a PNG or WebP with alpha. Smooth edges, glass, the shadows on the floor and the glow let through as much of the page as they should, so the model stands on a website or a slide as if it had been drawn there. The shadows fade away toward the borders, so nobody sees where the picture ends. Or the page is a color, `-background white`, then only the shadows can be seen of the floor.
- **Glow**: a screen can't show how bright a lamp is, or the sun. What gets brighter than white in pbr shading shines onto the picture around it instead, as in a camera or an eye. That light is added before the tone mapping, so it keeps its color, and a picture with nothing that bright in it stays exactly as it is (`-glow`).
- **Glass and smoke**: materials that let through some of what is behind them, from `alphaMode` `BLEND` in glTF and `d` or `Tr` in MTL files, with alphas of their textures and vertices. Nothing has to be sorted for it: every pixel collects its layers and mixes them from the farthest to the nearest, so they are right in any order of the triangles, also where surfaces cut through each other. In pbr shading it is light that gets mixed, so a lamp behind a pane of glass still shines. Where a texture is solid it hides what is behind it as always, so leaves that only fade at their edges take 1.3 to 1.6 times as long as leaves that are cut out.
- **Unlit materials** (`KHR_materials_unlit` in glTF), for scans that have their light in the picture already, for labels and painted shadows: with every shading their pixels have exactly the colors of the texture. No light, shadow, exposure or tone mapping changes them, and white ones don't glow. They still cast shadows, and give the light they get back to what is around them.
- **Lights and shadows**: ambient light and up to 4 directional lights, each with its own diffuse and specular color, fixed in the world or moving with the camera; presets `camera`, `sun` and `studio`, and `none` for physically based shading (`-lights`). One light can cast shadows (`-shadows`): the renderer draws the depth seen from the light into a shadow map with the same rasterizer, and every pixel looks up how much of the light gets past what is in there. The sun is a disc, so the edges of its shadows get softer the farther away what casts them is, sharp at the foot of a pole and soft at its top. An offset along the normal keeps surfaces from shadowing themselves (no shadow acne). `-floor` puts a floor under the model to catch them.
- **Other shading modes**: flat (per face), smooth (Blinn-Phong for every pixel with interpolated normals) and normals (view-space normals as colors), all with two-sided lighting

### Textures

- **Filtering**: textures with mipmaps that repeat, end or get mirrored at their edges, with nearest, bilinear, trilinear or anisotropic filtering (up to 16 samples along the pixel's footprint). The mip level comes from exact per-pixel derivatives of the texture coordinates, computed from the edge functions instead of from differences between neighbouring pixels. Pixel art stays pixel art: where a glTF file asks for it (`magFilter` `NEAREST`), the texels are squares up close, with smooth edges between them.
- **Cutouts**: leaves, fences, chains and other surfaces with holes in their texture, from `map_d` in MTL files (the alpha of the image, its brightness, or the channel `-imfchan` names) and from `alphaMode` `MASK` in glTF. A pixel where the texture is see-through is left out before its depth is written, so what is behind shows through whatever order the triangles come in, and shadows have the holes too. MSAA smooths the edges of the holes as well. The smaller mip levels of a cutout keep as much of it solid as the full size texture, so grass and leaves don't thin out in the distance, and they don't get a fringe in the color of the texels nobody can see, often black or white. Triangles without a cutout don't pay for it: they run their own copy of the inner loop.
- **Normal maps**: `norm`, `map_Bump` and `bump` with `-bm`, in tangent space (green points up, as in Blender and OpenGL). Gray bump maps hold heights and get turned into normal maps when they are loaded. Tangents per vertex come from the texture coordinates; vertices where a texture is mirrored are kept apart, so mirrored halves light correctly. A flat normal map changes no pixel.

### Files

- **glTF 2.0** with a JSON parser of its own: `.gltf` files with their buffers and images next to them or inside as data URIs, and binary `.glb`. The meshes of the scene with the transforms of their nodes (mirroring ones too), triangles, strips and fans, every kind of accessor (interleaved, sparse, normalized, `KHR_mesh_quantization`), `EXT_mesh_gpu_instancing`, vertex colors, materials (base color, metallic and roughness, normal, occlusion and emissive, with their textures) with any set of texture coordinates and `KHR_texture_transform`, `KHR_materials_emissive_strength`, `KHR_materials_pbrSpecularGlossiness`, `KHR_materials_unlit`, cutouts (`alphaMode` `MASK` with its `alphaCutoff`) and see-through materials (`BLEND`). Every index, offset and count in the file is checked before it is used, so a broken file fails with the reason instead of reading past a buffer.
- **Animations** from glTF files: nodes that turn, move and scale, skins whose vertices follow up to 8 bones each, and morph targets, with keys that jump, go straight or follow a curve. Several clips play at once when they move different things. All threads put the model into its next pose, 0.1 ms for a robot with 34,000 vertices, and normals, tangents, culling and shadows go along. The viewer plays them, and `-time` picks a moment for a picture. In a program a pose is a few numbers per bone, which it can mix or change itself.
- **Wavefront OBJ** (`v`, `vt`, `vn`, `f` with `v`, `v/vt`, `v//vn`, `v/vt/vn` and negative indices, `mtllib`, `usemtl`), including vertex colors (`v x y z r g b`), and MTL materials with `Kd`, `d` or `Tr`, `map_Kd` and its options `-s`, `-o` and `-clamp`. Paths written on Windows (backslashes, different upper/lower case) are still found.
- **Images**: PNG (every color type and bit depth, interlaced, own inflate), JPEG (baseline and progressive, any whole-number chroma subsampling, CMYK; pixels identical to libjpeg-turbo; AVX2 inverse DCT and color conversion), WebP (lossy, lossless and with alpha; pixels identical to libwebp), TGA (raw and RLE; true color, gray and color mapped), PNM (P2, P3, P5, P6) and Radiance `.hdr` for environments. The images of a model are loaded on all cores.
- **Output** as PNG or WebP, with or without alpha and animated too, or as PPM. The PNG encoder has its own deflate, and its files are about as small as zlib's default level makes them. The WebP encoder writes lossy pictures, on average 6 to 12 % smaller than those of libwebp that look as good and 42 to 50 % with alpha, and lossless ones that are 32 % smaller than the PNGs.
- Mesh preparation: fan triangulation of polygons, smooth normals with a 60° crease angle when the file has none, consistent winding (inconsistently wound faces get flipped to match their neighbours), vertex deduplication

### Program and library

- Interactive GTK4 viewer: orbit, pan, zoom, switch shading, lights, sky, culling, texture filtering and MSAA live, drop another model or a panorama onto it
- Headless rendering into a file, and a benchmark mode
- **Turntables** (`-turntable`): an animated picture for which the camera goes once around the model while its animation plays, and that goes on and on without a jump
- **Usable as a library** (`openrast::core`): one header, `add_subdirectory()`/`FetchContent`, `find_package(openrast)` or pkg-config; see [Use as a library](#use-as-a-library)

## Current limitations

- What is see-through fades as a whole, with what it mirrors. There is no glass that bends the light or colors it by its thickness (`KHR_materials_transmission`, `illum` 4 to 9 in MTL files). Its shadows are all or nothing: it casts one where it hides at least half of what is behind it.
- Only one light casts shadows, the first one or the sun.
- In pbr shading polished surfaces mirror the environment but not each other: where something else is in the way they only take on its color.
- Soft shadows and bounced light are computed for a grid of at most 64 points along the longest side of the model. Folds smaller than its cells stay bright without an occlusion map, a little light gets around the edges of walls that have no thickness, and both are only up to date again a moment after the light has changed. While a model moves they are coarser, and all bounced light has the same color. When they take longer than 33 ms per picture the window leaves them out until the model stops.
- Flat and smooth shading only use the color, the texture, an alpha mask for cutouts and the bump or normal map of a material: how metallic or rough it is and whether it glows shows in pbr shading.
- A panorama is a picture without depth: on its ground (`-floor`) things that stand up close to where it was taken look flattened. Clouds are only in photos, the computed sky is clear.
- Of glTF files, points and lines are left out, and so are the extensions for clear coat, glass, cloth and other special materials. Draco or meshopt compressed meshes fail with a message saying so. Textures of one material that use different texture coordinates all get those of the first one.
- JPEG images with arithmetic coding, 12-bit samples or the lossless mode are not supported, and neither are KTX2 and AVIF textures in glTF files. Of animated images only the first picture is read.
- One model at a time, in the viewer with an optional floor or ground.
- The build needs Linux and a CPU with AVX2 and FMA, the window needs GTK 4.6.

## Build requirements

- Linux
- CMake 3.20 or newer
- Ninja
- A C++17-capable compiler: GCC or Clang
- A CPU with AVX2 and FMA3 support
- Optional, for the interactive window: the development headers of GTK 4.6 or newer, and `pkg-config`. Without them the build
  leaves out `-gtk` and says so; rendering to an image, the benchmark and the tests work the same.
- Optional, for `make compare`: the EGL and OpenGL headers and Mesa (`libegl-dev libgl-dev libopengl-dev libegl-mesa0 libgl1-mesa-dri`).
- Optional, for `make docs`: Doxygen and Graphviz (`doxygen graphviz`).

On Debian or Ubuntu the first command of the [quick start](#quick-start) installs what the build and the window need.

## Build

`make` builds everything, as in the [quick start](#quick-start). The Makefile is a thin wrapper around CMake, which can be called directly too:

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

`-DOPENRAST_GTK=OFF` builds without the window even when GTK4 is installed. `-DOPENRAST_BUILD_APP=OFF`, `-DOPENRAST_BUILD_TESTS=OFF` and `-DOPENRAST_BUILD_EXAMPLES=OFF` leave out the program, the tests and the examples; see [Use as a library](#use-as-a-library).

Useful `make` targets:

| Target | Description |
| --- | --- |
| `make` | Configure (if needed) and build into `build/`. |
| `make clean` | Delete `build/` and the other `build-*` directories the targets below create. |
| `make rebuild` | Clean, then build. |
| `make gtk` | Open the real-time preview of `MODEL` with the depth buffer. |
| `make bench` | Run the headless benchmark on `MODEL`. |
| `make test` | Build and run the unit tests (`build/openrast_tests`), every group in a process of its own. `ARGS="raster texture"` runs only those groups. |
| `make models` | Generate the test models (torus, cube, 100k and 400k triangle knots, a textured torus, a checkerboard plane, a torus with normal maps, one full of holes, spheres of gold, copper and plastic, a room with colored walls, a knot that glows, glass balls with lamps in them, and jellyfish that swim) into `models/`. |
| `make asan` | Build with AddressSanitizer and UBSan into `build-asan/`; run the tests there with `build-asan/openrast_tests`. |
| `make fuzz` | Build the libFuzzer targets with Clang into `build-fuzz/` and run one (`FUZZER=image`, `model` or `gltf`, `FUZZ_TIME` seconds). |
| `make compare` | Render the test models with OpenRast and with Mesa's llvmpipe: check that the images match, then time both (`QUICK=1` for a short run). See [bench/RESULTS.md](bench/RESULTS.md). |
| `make speed` | Compare the working tree with another version of OpenRast (`BASE=`, a commit, branch or tag): the frame times of eleven scenes, and whether their pictures are still the same. See [docs/testing.md](docs/testing.md#speed). |
| `make docs` | Generate the API reference with Doxygen into `build-docs/html/`. See [Documentation](#documentation). |
| `make media` | Render the animations and pictures of this README into `docs/media/` (needs `ffmpeg`; the window recording also `xvfb`, `xdotool` and `openbox`). |
| `make release` | Build the release zip into `dist/`: the program for any x86-64 CPU with AVX2 and FMA, test models and a readme. Pushing a `v*` tag builds it in CI and publishes it on the [releases page](https://github.com/Dogwalker-kryt/OpenRast/releases) with that version's notes from [CHANGELOG.md](CHANGELOG.md). |

`make gtk` and `make bench` generate their test model if it doesn't exist yet. Variables: `MODEL` (default `models/knot_100k.obj`), `FRAMES` (default 200), `W`/`H` for the framebuffer size, and `ARGS` for extra flags:

```sh
make bench MODEL=models/knot_400k.obj W=1920 H=1080 FRAMES=100
make gtk MODEL=path/to/your.obj
```

The executable is `build/openrast`.

The project is compiled with AVX2, FMA3, and `-march=native`; the resulting binary requires AVX2/FMA3 and is tuned for the machine used to build it. It may not run on older or different CPUs. `-DOPENRAST_ARCH=x86-64-v3` builds for any CPU with AVX2 and FMA instead. On a CPU without AVX2 or FMA, the program stops with a message that says which one is missing instead of crashing, and `cmake` already stops when `native` would build for such a CPU.

## Use as a library

Everything except the window is the static library `openrast::core`. One header brings in all of it:

```cpp
#include <openrast.hpp>

openrast::mesh_t mesh;
std::string error;
if (!openrast::mesh_load("model.glb", &mesh, nullptr, &error)) { /* error says why */ } // .obj, .gltf or .glb

const mat4f_t model_matrix = openrast::fit_model_matrix(&mesh);
openrast::camera_t camera;
camera.distance = openrast::fit_camera_distance(&camera, 1920.0f / 1080.0f);

openrast::FB2 *fb = openrast::create_FB2(1920, 1080);
openrast::DB *db = openrast::create_DB(1920, 1080);
openrast::renderer_t renderer(0); // one thread per physical core
openrast::render_settings_t settings;
settings.msaa = 4;
const color_t background = 0xFF202830;
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
openrast::png_write("model.png", fb->buffer, fb->width, fb->height, &error);
```

Everything is in namespace `openrast`, except the parts written in C (vectors, matrices, the OBJ parser), whose names have prefixes. [examples/render_obj.cpp](examples/render_obj.cpp) is this as a complete program, [docs/api.md](docs/api.md) has more. There are three ways to get the library into your project:

**As a part of your CMake project**, with `add_subdirectory()` or `FetchContent`. Only the library is built then, without the program, the tests and the window, and `cmake --install` of your project leaves OpenRast out (`-DOPENRAST_INSTALL=ON` puts it in):

```cmake
include(FetchContent)
FetchContent_Declare(openrast GIT_REPOSITORY https://github.com/Dogwalker-kryt/OpenRast.git GIT_TAG main)
FetchContent_MakeAvailable(openrast)

target_link_libraries(your_program PRIVATE openrast::core)
```

**Installed**, then found with `find_package()` (see [examples/consumer](examples/consumer/CMakeLists.txt)):

```sh
cmake -S . -B build -G Ninja -DOPENRAST_BUILD_APP=OFF -DOPENRAST_BUILD_TESTS=OFF -DOPENRAST_BUILD_EXAMPLES=OFF
cmake --build build
cmake --install build --prefix ~/.local
```

```cmake
find_package(openrast 0.1 REQUIRED)
target_link_libraries(your_program PRIVATE openrast::core)
```

**Installed, without CMake**, through pkg-config:

```sh
PKG_CONFIG_PATH=~/.local/lib/pkgconfig g++ -std=c++17 -O2 your_program.cpp $(pkg-config --cflags --libs openrast)
```

The headers use AVX2 and FMA intrinsics, so code that includes them is compiled with `-mavx2 -mfma`; `openrast::core` and the pkg-config file add both. The library itself is compiled with `-march=${OPENRAST_ARCH}` (`native` by default). The version is in `openrast_version.h` (`OPENRAST_VERSION_STRING`, ...). CI installs the library and builds the example against it both ways on every push.

## Run

Name a model to see it in a window, an `.obj`, `.gltf` or `.glb` file. Options can come before or after it:

```sh
build/openrast model.glb
build/openrast model.glb -env sky -shadows -floor -msaa 4
```

<p align="center"><img src="docs/media/viewer.webp" width="804" alt="The window with a knot of 102,400 triangles that turns. The sun goes down and comes up again, then the knot is dragged around and zoomed in on, and the sun wanders around it with its shadow"></p>

The model spins until you drag it. Drop another one onto the window to see that, or an `.hdr` panorama to have its light and to see it behind the model. The window title shows the model's name, the shading mode, the texture filter (for textured models), culling, MSAA, the lights and shadows, the frames per second while the picture moves, the rasterizer's own time per frame and the triangle count. Close the window, press `q` or press Ctrl+C in the terminal to quit; a summary is printed on exit.

| Input | Action |
| --- | --- |
| Left drag | Orbit around the model |
| Right or middle drag | Pan |
| Scroll | Zoom |
| `Space` | Start or stop spinning |
| `1` `2` `3` `4` | Flat, smooth, normals or pbr shading |
| `m` | Next shading mode |
| `c` | Next culling mode: auto (leave out hidden back faces), off, on (all back faces) |
| `t` | Next texture filter (nearest, bilinear, trilinear, anisotropic) |
| `a` | Toggle 4× MSAA (smooth edges) |
| `n` | Toggle normal maps |
| `l` | Next lights (camera, sun, studio; in pbr shading also none) |
| `s` | Toggle shadows |
| `f` | Toggle the floor |
| `e` | In pbr shading: next environment (studio, sky, the `.hdr` file that was opened last) |
| `b` | In pbr shading: the environment behind the model (off, sharp, blurred). Off is the color of `-background`, else black |
| `←` `→` | In pbr shading: turn the environment |
| `↑` `↓` | In pbr shading: the sun of the sky up or down |
| `+` `-` | In pbr shading: brighter or darker by a third of a stop |
| `o` | In pbr shading: toggle soft shadows |
| `i` | In pbr shading: toggle bounced light |
| `g` | In pbr shading: toggle the glow around very bright things |
| `k` | Stop or go on with the animation |
| `,` `.` | One step of the animation back or forward |
| `x` | Next animation, when the file has more than one |
| `r` | Reset the camera |
| `Ctrl+O`, or drop files onto the window | Open another model (`.obj`, `.gltf` or `.glb`) or an `.hdr` panorama |
| `F5` | Read the model's file again after a change. The camera and the animation stay where they are |
| `p` | Save a screenshot, `openrast-<date>-<time>.png` in the working directory |
| `q`, `Esc` | Quit |

With `-png` or `-webp` it writes a picture instead, without a window:

```sh
build/openrast model.obj -w 1920 -h 1080 -shade flat -png model.png
build/openrast model.obj -shadows -floor -msaa 4 -background transparent -png model.png  # for any page
build/openrast model.glb -shadows -floor -msaa 4 -w 480 -h 300 -turntable -webp model.webp  # animated, the camera goes around it
```

Benchmark without a window. This renders N frames during one full camera turn and prints average, median, min, max and p99 frame times plus triangles per second:

```sh
build/openrast model.obj -bench 200
build/openrast model.obj -w 1920 -h 1080 -threads 1 -bench 100
```

### Command-line options

| Option | Alias | Description |
| --- | --- | --- |
| `<path>` | — | The model: Wavefront `.obj`, or glTF 2.0 `.gltf` or `.glb`. Opens the window, unless `-png`, `-webp`, `-ppm` or `-bench` say what else to do. |
| `-model <path>` | `-obj <path>` | The model, but without `-gtk` there is no window. Without a model some demo triangles are drawn. |
| `-gtk` | — | Open the window, whatever else there is to do. |
| `-png <path>` | — | Write the rendered framebuffer to a PNG file (after the window closes, with `-gtk`). |
| `-webp <path>` | — | The same as a WebP file, which is a lot smaller. |
| `-quality <0-100>` | — | Of the WebP file: with less it gets smaller, 100 is lossless (default 85). |
| `-ppm <path>` | — | The same as a binary PPM (P6) file. |
| `-turntable [seconds]` | — | The `-png` or `-webp` is an animated one that goes on and on: the camera goes around the model, and an animation plays. Without a number it takes about 6 seconds, as long as a whole number of rounds of the animation. Another length makes that a bit faster or slower, so that the end fits the beginning. |
| `-fps <n>` | — | Frames per second of a turntable, up to 60 (default 25). |
| `-turns <n>` | — | How often the camera of a turntable goes around the model, below 0 the other way (default 1). With 0 it stands still, and only an animation plays. |
| `-width <pixels>` | `-w <pixels>` | Framebuffer width (default 1000). |
| `-height <pixels>` | `-h <pixels>` | Framebuffer height (default 500). |
| `-shade <mode>` | — | `flat`, `smooth`, `normals` or `pbr` (default `smooth`, or `pbr` with one of the next ten options). |
| `-env <what>` | — | pbr: the light from all around: `studio` (a built-in photo studio, the default), `sky` (computed, with a sun), or a Radiance `.hdr` panorama 360° wide and 180° high. A sun in that becomes a light of its own. |
| `-sun <degrees>` | — | pbr: `-env sky` with the sun this high above the horizon, from -18 (night) to 90 (default 35). |
| `-envturn <degrees>` | — | pbr: turn the environment around the model, with its sun, counterclockwise seen from above. |
| `-background <what>` | — | pbr: the environment behind the model, `sharp` (the default with `-env` or `-sun`) or `blurred`, or `off`. With every shading: `white`, `black` or a color like `ff8800`, or `transparent` for a `-png` or `-webp` with alpha. On bright pages its glow looks like mist, `-glow off` leaves that out. |
| `-exposure <factor>` | — | pbr: all light times this, 0.001 to 1000 (default 1). |
| `-metallic <0-1>` | — | pbr: how metallic all materials are, instead of what they say; their maps still vary it. Unlit ones don't change. |
| `-roughness <0-1>` | — | pbr: the same for the roughness, from polished (0) to dull (1). |
| `-softshadows <on\|off\|directions>` | — | pbr: soft shadows in the light from all around, looked at from 128 directions or as many as you say, 16 to 4096. More make them smoother and take longer (default `on`). A model that moves has quicker ones, from a quarter as many. |
| `-bounces <n>` | — | pbr: how often light goes on from one surface to the next, up to 64, 0 = never (default 4). Only together with soft shadows. |
| `-glow <on\|off\|0-1>` | — | pbr: what is brighter than white shines onto the picture around it. A number says with how much of its light (default `on`, which is 0.2). |
| `-filter <mode>` | — | Texture filter: `nearest`, `bilinear`, `trilinear` or `anisotropic` (default `trilinear`). |
| `-cull [auto\|on\|off]` | — | Leave out triangles that face away: those that can't be seen, which are the backs of closed models from outside and those of one-sided glTF materials (`auto`, the default), all of them (`on`, also without a value; open models get holes), or none. |
| `-msaa <samples>` | — | `1` or `4` samples per pixel; 4 smooths the edges (default 1). |
| `-normalmaps <on\|off>` | — | Use the bump and normal maps of the materials in smooth and pbr shading (default `on`). |
| `-lights <preset>` | — | `camera` (one light that moves with the camera, the default), `sun` (one white light high up in the world) or `studio` (a warm key, a cool fill and a rim light). For pbr shading also `none`, which is its default: the sun of the environment always shines, when it has one. Next to other lights the environment is half as bright. |
| `-shadows` | — | The first light casts shadows. In pbr shading that is the sun of the environment; when it has none and there are no lights either, this turns on `-lights sun`. |
| `-floor` | — | A floor under the model that catches the shadows. With a background the model stands on its ground instead, and of the ground of a color or a transparent one only the shadows can be seen. |
| `-animation <what>` | — | The name or the number (from 1) of one of the animations in a glTF file, or `off` for the model without them (default all those that move different things, together). |
| `-time <seconds>` | — | How far the animation has got, in a picture or when the window opens (default 0). |
| `-threads <n>` | — | Render threads, 0 = one per CPU core the program may use (default 0): with `taskset` or in a container with a CPU limit that can be fewer than the machine has. |
| `-bench <frames>` | — | Render the given number of frames headlessly while the camera turns once, then print frame-time statistics. An animation goes on by 1/60 s per frame. |
| `-yaw <degrees>` | — | Turn the camera around the model (default 34.4). |
| `-pitch <degrees>` | — | Look from above (positive) or below (negative), up to 88.8 (default 20.1). |
| `-zoom <factor>` | — | Multiply the camera distance the model is fitted at; below 1 moves closer (default 1). |
| `-depth` | `-z` | Depth buffer for the demo triangles; models always use one. |
| `-help` | — | Print the options and window controls. |

The GTK window requires a graphical session; images can be written without opening one. A 1080p frame takes about 100 ms to encode as PNG, which is about as long as libpng with zlib's default level takes and gives files of about the same size. As WebP it takes about as long, or 0.4 seconds when it is lossless.

### Performance

Median time for a frame of 1280 × 720 on 4 cores of a cloud VM (Intel Xeon, 2.3 GHz), from clearing the buffers to the finished picture, while the camera goes once around the model:

| | knot, 102k triangles | textured torus, 4k triangles | torus with a normal map, 9k triangles |
| --- | ---: | ---: | ---: |
| **smooth shading** | **1.3 ms** | **0.8 ms** | **1.5 ms** |
| on one thread | 4.1 ms | 2.7 ms | 5.5 ms |
| with 4× MSAA (`-msaa 4`) | 2.6 ms | 1.3 ms | 2.2 ms |
| with three colored lights (`-lights studio`) | 2.0 ms | 0.9 ms | 1.8 ms |
| with a floor and shadows (`-shadows -floor`) | 4.4 ms | 2.5 ms | 3.3 ms |
| with anisotropic filtering (`-filter anisotropic`) | – | 1.2 ms | 2.7 ms |
| **physically based** (`-shade pbr`) | **2.3 ms** | **1.8 ms** | **2.6 ms** |
| on one thread | 8.1 ms | 6.8 ms | 9.5 ms |
| with 4× MSAA | 4.5 ms | 2.5 ms | 3.6 ms |
| **under the sky** (`-sun 20`) | **3.5 ms** | **2.9 ms** | **3.8 ms** |
| with the ground and shadows | 4.7 ms | 3.8 ms | 4.5 ms |
| with all of that and 4× MSAA | 7.3 ms | 4.7 ms | 5.8 ms |

Shadows cost more in smooth shading, because its light follows the camera there and the shadow map has to be drawn again for every frame. The sun stays where it is, so its map stays too.

Many small objects are cheap: a cube takes about 4 µs, each in a `render_mesh()` call of its own, so 200 of them add not even 1 ms to a frame. With MSAA it's 9 µs.

Some things take their time once, or whenever the light changes:

| | 4 cores | 1 core |
| --- | ---: | ---: |
| load an OBJ file of 15 MB with 410k triangles | 100 ms | 100 ms |
| load Sponza from the [glTF sample models](https://github.com/KhronosGroup/glTF-Sample-Assets), 262k triangles and 69 images with 71 million pixels | 0.3 s | 0.9 s |
| load an `.hdr` panorama of 2048 × 1024 pixels | 70 ms | 180 ms |
| compute the sky | 25 ms | 80 ms |
| soft shadows and bounced light, depending on the model | 0.1 to 0.4 s | 0.2 to 1.6 s |
| the coarser ones of a model that moves, for every frame | 2 to 15 ms | 6 to 48 ms |

And smooth shading on a laptop with an AMD Ryzen AI 9 HX 370 (12 cores), measured with an earlier version. The runs on one thread are pinned to one of its fast cores (`taskset -c 2`):

| Model | Size | 1 thread | 12 threads |
| --- | --- | ---: | ---: |
| knot, 102k triangles | 1000 × 500 | 4.2 ms | 0.9 ms |
| knot, 410k triangles | 1000 × 500 | 10.7 ms | 2.3 ms |
| knot, 410k triangles | 1920 × 1080 | 17.2 ms | 3.6 ms |
| torus, 2.3k triangles | 1920 × 1080 | 2.3 ms | 0.6 ms |
| textured torus, 4.1k triangles, bilinear | 1920 × 1080 | 4.9 ms | 1.0 ms |
| textured torus, 4.1k triangles, trilinear | 1920 × 1080 | 7.3 ms | 1.3 ms |

`make bench` measures on your machine, see [above](#run).

### Compared with Mesa llvmpipe

[llvmpipe](https://docs.mesa3d.org/drivers/llvmpipe.html) is Mesa's software OpenGL driver: it JIT-compiles shaders with LLVM and renders on all cores. `make compare` renders the same mesh with the same matrices, light, shading formula, buffers and texture mip levels with both, checks that the images match and times one camera turn.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/benchmark-dark.svg">
  <img src="docs/media/benchmark-light.svg" alt="Bar chart: how many times faster OpenRast renders than llvmpipe at 1920 × 1080. On a 4-core Xeon virtual machine 1.6× to 3.3× with one thread and 2.4× to 5.0× with all cores; on a 12-core Ryzen AI 9 HX 370 laptop, with an earlier version, 1.4× to 3.4× with one thread and 1.9× to 7.9× with all cores. The lead is largest on the 100k and 400k triangle knots.">
</picture>

Median frame times on a 4-core virtual machine (Intel Xeon, 2.3 GHz), smooth shading, OpenRast / llvmpipe:

| Scene | Size | 1 thread | 4 threads |
| --- | --- | --- | --- |
| torus, 2.3k triangles | 1920 × 1080 | 3.1 / 5.2 ms (**1.6×**) | 0.8 / 2.2 ms (**2.7×**) |
| textured torus, 4.1k triangles | 1920 × 1080 | 6.4 / 11.9 ms (**1.9×**) | 1.7 / 4.0 ms (**2.4×**) |
| knot, 102k triangles | 1920 × 1080 | 10.1 / 32.6 ms (**3.2×**) | 3.2 / 16.3 ms (**5.0×**) |
| knot, 410k triangles | 1920 × 1080 | 25.1 / 81.9 ms (**3.3×**) | 7.2 / 35.7 ms (**5.0×**) |
| textured torus, close-up | 3840 × 2160 | 69.3 / 116.0 ms (**1.7×**) | 17.5 / 33.7 ms (**1.9×**) |

OpenRast is faster in all 34 configurations: by 2.1× to 8.8× on the big meshes, where llvmpipe transforms the vertices on one thread, and by 1.6× to 3.3× where the time goes into the pixels. Method, all results and caveats: [bench/RESULTS.md](bench/RESULTS.md).

## Documentation

- **[docs/architecture.md](docs/architecture.md)** follows a model from the `.obj` or glTF file to the finished image: loading, animations, the vertex stage, clipping, exact rasterization, shading, textures, the sky, soft shadows and bounced light, the background and the threads, with the file and function for each step.
- **API reference**: `make docs` generates it from the comments in the code into `build-docs/html/index.html` (needs `doxygen` and `graphviz`). Its start page, [docs/api.md](docs/api.md), says where to begin and shows how to render a model with the classes directly. CI builds it on every push and keeps the HTML as the `api-reference` artifact of the run.
- **[docs/testing.md](docs/testing.md)**: what the tests and fuzzers check, and what they compare it with.
- **[bench/RESULTS.md](bench/RESULTS.md)**: OpenRast compared with Mesa's llvmpipe.

## Tests

```sh
make test
```

More than 18,000 checks compare OpenRast with formulas, with simpler second versions of its code in double precision, with rays and paths followed one by one, and with the same picture made in another way: that triangles sharing an edge never leave a gap or draw a pixel twice, that every thread count gives the same picture to the last bit, that white things in white surroundings can't be seen, that a room whose walls all glow is as bright as a formula says, that JPEG images decode to exactly the pixels of libjpeg-turbo, that broken files fail with the right reason. Three fuzzers feed random input to everything that reads files. [docs/testing.md](docs/testing.md) has all of it.

GitHub Actions (`.github/workflows/ci.yml`) runs the tests with GCC and Clang on every push, again under AddressSanitizer and UBSan and with other C and C++ libraries (musl and libc++), and the fuzzers for a minute each. It also installs the library and builds the example against it, builds the API reference, checks that OpenRast draws the same images as Mesa's llvmpipe, and measures whether a change makes it faster or slower.

## Project layout

```text
src/
├── openrast.hpp      # The library's one header to include
├── rasterizer/       # Triangles into pixels with AVX2, framebuffer and depth buffer, vectors and matrices
├── render/           # Meshes and their poses, materials, textures, lights, shadows, sky, the frame and its threads
├── obj_parser/       # Wavefront OBJ
├── gltf/             # glTF 2.0 (.gltf, .glb) with its animations, and a JSON parser
├── image/            # PNG, JPEG, WebP, TGA, PNM and .hdr decoders, PNG and WebP encoders
├── gtkui/            # The GTK4 window
└── main.cpp          # The program: options, files, window
examples/             # A model into a PNG image with the library, and a CMake project that uses the installed one
tests/                # Unit tests, fuzz/ has the fuzzers and data/ the test images
bench/                # The comparison with Mesa llvmpipe, and of two versions with each other
docs/                 # architecture.md, api.md, testing.md, and media/ with the pictures of this README
scripts/              # Test models and images, the pictures of this README, the release zip
cmake/                # Templates for the CMake package, the pkg-config file and the version header
```

[docs/architecture.md](docs/architecture.md#where-things-are) says what every file in `src/` does.

## Development direction

Possible next steps: clear glass, loading more than one model, and runtime CPU-feature dispatch for portable binaries. These are ideas for future work, not features available in the current build.

## Contributing

Bug reports, focused fixes, and small feature contributions are welcome. Please open an issue to discuss larger changes before submitting a pull request. Include build steps and a concise description of how a rendering change was tested.

## License

It's licensed under the GPL-3.0 licence

## Project links

- [Source repository](https://github.com/Dogwalker-kryt/OpenRast)
- [Report a bug or request a feature](https://github.com/Dogwalker-kryt/OpenRast/issues)
