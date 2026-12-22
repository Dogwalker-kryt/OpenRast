# OpenRast

**A small CPU software rasterizer built from scratch in C++17.**

<p align="center">
  <img src="docs/media/hero.gif" alt="A shiny knot in all colors stands on a plain under an evening sky and throws a long shadow, while the camera circles around it from the blue side of the sky to the sun and back">
  <br>
  <sub>A knot of 409,600 triangles under a computed sky, drawn by OpenRast without a GPU: 38 frames per second at 1440 × 720 on 4 cores of a cloud VM, here at half the size.</sub>
</p>

OpenRast is an in-progress graphics project for experimenting with the fundamentals of rasterization: turning triangle geometry into pixels, storing those pixels in a framebuffer, and viewing or exporting the result. It renders Wavefront OBJ models with their MTL materials and glTF 2.0 models (`.gltf` and `.glb`), with their textures, a perspective camera, clipping, a depth buffer and flat, smooth (per-pixel Blinn-Phong), physically based or normal-visualizing shading, with shadows and light that goes from surface to surface, in front of a computed sky or a panorama photo, on all CPU cores, with an interactive GTK4 viewer and PNG or PPM image output.

> **Status: work in progress.** This is an experimental learning project, not a complete 3D renderer or a stable graphics library. Interfaces and features may change.

> **Formerly DwRast.** Until December 2026 the project was called DwRast and the repository `Dwrast-Rasterizer`; links to the old address are redirected here. Older commits and pull requests still use the old name; the executable was `dwrast_rasterizer`, the namespace `dwrast::` and the CMake options started with `DWRAST_`.

## Current features

- Edge-function rasterization, 8 pixels at a time with AVX2/FMA
- **Watertight**: vertices are snapped to 1/16 pixel and edge functions are computed exactly (float for triangles up to 255 px, double above), together with the top-left fill rule. Triangles sharing an edge or vertex never leave a gap or draw a pixel twice.
- **4× MSAA** (`-msaa 4`): coverage and depth for 4 samples per pixel, each as exact and watertight as a pixel center without it, shaded once per pixel. Tiles nothing is drawn into cost nothing extra; a frame takes about 1.4 to 1.7 times as long.
- Perspective-correct interpolation of normals, vertex colors and texture coordinates, depth buffer with NDC depth
- Clipping in clip space against the near plane and a guard band; triangles fully outside the view are rejected early
- Shading modes: flat (per face), smooth (per-pixel Blinn-Phong with interpolated normals), pbr (physically based) and normals (view-space normals as colors); two-sided lighting
- **Culling that can't go wrong** (`-cull auto`, the default): loading a model finds out which of its connected pieces are closed. Seen from outside their back faces are always hidden, so they are left out, about half of all triangles; from inside, or when the near plane cuts a model open, everything is drawn. One-sided glTF materials only show their front. `-cull on` leaves out every back face, `-cull off` none.
- **Physically based shading** (`-shade pbr`): a material is a color, how metallic and how rough it is. Surfaces consist of tiny mirrors (GGX microfacets, with the light that bounces between them) and are lit from all around, by a built-in photo studio, a computed sky or any Radiance `.hdr` panorama (`-env`), which polished ones mirror; directional lights and their shadow come on top. It works in linear light, with `-exposure` and tone mapping at the end. Of glTF materials it uses the metallic, roughness, occlusion and emissive values with their textures. MTL files can say it with `Pm`, `Pr` and `Ke` and their maps, otherwise the roughness comes from their highlight (`Ks`, `Ns`).
- **Sky, sun and backgrounds**: `-env sky` computes a clear sky with the sun at any height (`-sun`), from noon to a sunset and the dusk after it: how air, haze and ozone scatter and swallow its light on the way around a round earth, and what gets scattered more than once. Its sun is a light that casts shadows. In a panorama the sun is found and becomes such a light too. `-background` shows the environment behind the model, sharp or blurred, and with `-floor` the model stands on its ground and throws its shadow there, in a photo as well.
- **Glow**: a screen can't show how bright a lamp is, or the sun. What gets brighter than white in pbr shading shines onto the picture around it instead, as in a camera or an eye. That light is added before the tone mapping, so it keeps its color, and a picture with nothing that bright in it stays exactly as it is (`-glow`).
- **Lights and shadows**: ambient light and up to 4 directional lights, each with its own diffuse and specular color, fixed in the world or moving with the camera; presets `camera`, `sun` and `studio`, and `none` for physically based shading (`-lights`). One light can cast shadows (`-shadows`): the renderer draws the depth seen from the light into a shadow map with the same rasterizer, and every pixel looks it up with 2 × 2 bilinear filtering (percentage-closer filtering). An offset along the normal keeps surfaces from shadowing themselves (no shadow acne). `-floor` puts a floor under the model to catch them.
- **Soft shadows and bounced light**: with `-shade pbr` it gets darker where the light from all around doesn't get to, in folds, between the parts of a model and on the ground below it. What is in its way gives light of its own color instead, so a red wall makes the white one next to it and the ground in front of it reddish, and glowing surfaces are lamps. OpenRast looks at the model from 256 directions, more of them where more light comes from, and follows the light from surface to surface 4 times (`-softshadows`, `-bounces`). That takes a fraction of a second when the light or the model has changed, spread over several pictures in the viewer, and then holds for every camera.
- **Textures**: MTL materials (`Kd`, `map_Kd` with its `-s`, `-o` and `-clamp` options), textures with mipmaps that repeat, end or get mirrored at their edges, nearest, bilinear, trilinear or anisotropic filtering (up to 16 samples along the pixel's footprint). The mip level comes from exact per-pixel derivatives of the texture coordinates, computed from the edge functions instead of from differences between neighbouring pixels. Pixel art stays pixel art: where a glTF file asks for it (`magFilter` `NEAREST`), the texels are squares up close, with smooth edges between them.
- **Cutouts**: leaves, fences, chains and other surfaces with holes in their texture, from `map_d` in MTL files (the alpha of the image, its brightness, or the channel `-imfchan` names) and from `alphaMode` `MASK` in glTF. A pixel where the texture is see-through is left out before its depth is written, so what is behind shows through whatever order the triangles come in, and shadows have the holes too. MSAA smooths the edges of the holes as well. The smaller mip levels of a cutout keep as much of it solid as the full size texture, so grass and leaves don't thin out in the distance. Triangles without a cutout don't pay for it: they run their own copy of the inner loop.
- **Normal maps**: `norm`, `map_Bump` and `bump` with `-bm`, in tangent space (green points up, as in Blender and OpenGL). Gray bump maps hold heights and get turned into normal maps when they are loaded. Tangents per vertex come from the texture coordinates; vertices where a texture is mirrored are kept apart, so mirrored halves light correctly. A flat normal map changes no pixel.
- Image decoders written from scratch, no libraries: PNG (every color type and bit depth, interlaced, own inflate), TGA (raw and RLE; true color, gray and color mapped), PNM (P2, P3, P5, P6) and JPEG (baseline and progressive, any whole-number chroma subsampling, CMYK; pixels identical to libjpeg-turbo; AVX2 inverse DCT and color conversion, a 12 MP photo takes about 70 ms on one core), and Radiance `.hdr` for environments. The images of a model are loaded on all cores.
- **Multithreaded**: the screen is split into 32 or 64 px tiles; threads first sort ranges of triangles into the tiles they touch, then draw whole tiles, heaviest first. The image is bit-for-bit the same as single-threaded. Small meshes drawn one call each, like the objects of a scene, stay cheap: such a call skips the empty tiles and doesn't wake the other threads.
- Mesh preparation: fan triangulation of polygons, smooth normals with a 60° crease angle when the file has none, consistent winding (inconsistently wound faces get flipped to match their neighbours), vertex deduplication
- Wavefront OBJ loading (`v`, `vt`, `vn`, `f` with `v`, `v/vt`, `v//vn`, `v/vt/vn` and negative indices, `mtllib`, `usemtl`), including OBJ vertex colors (`v x y z r g b`). Material and texture paths written on Windows (backslashes, different upper/lower case) are still found.
- **glTF 2.0** loading, with a JSON parser of its own: `.gltf` files with their buffers and images next to them or inside as data URIs, and binary `.glb`. The meshes of the scene with the transforms of their nodes (mirroring ones too), triangles, strips and fans, every kind of accessor (interleaved, sparse, normalized, `KHR_mesh_quantization`), `EXT_mesh_gpu_instancing`, vertex colors, materials (base color, metallic and roughness, normal, occlusion and emissive, with their textures) with any set of texture coordinates and `KHR_texture_transform`, `KHR_materials_emissive_strength`, `KHR_materials_pbrSpecularGlossiness`, and cutouts (`alphaMode` `MASK` with its `alphaCutoff`). Every index, offset and count in the file is checked before it is used, so a broken file fails with the reason instead of reading past a buffer.
- Interactive GTK4 viewer: orbit, pan, zoom, switch shading, culling, texture filtering and MSAA live
- Headless benchmark mode, and PNG or PPM (P6) output: the PNG encoder is written from scratch too, with its own deflate, and its files are about as small as zlib's default level makes them
- **Usable as a library** (`openrast::core`): one header, `add_subdirectory()`/`FetchContent`, `find_package(openrast)` or pkg-config; see [Use as a library](#use-as-a-library)
- Unit tests for watertightness (per pixel and per MSAA sample), interpolation, mesh building, clipping, multithreaded determinism, MSAA, lights, shadows, soft shadows and bounced light, normal maps, physically based shading, environments, skies, backgrounds, the glow, cutouts, culling, image decoding, texture sampling and materials

## Gallery

**Shading modes**: flat (one color per face), smooth (per-pixel Blinn-Phong with interpolated normals), normals (view-space normals as colors) and pbr (physically based, here as polished plastic with `-roughness 0.2`), on the 2,304 triangle test torus with vertex colors (`-shade flat|smooth|normals|pbr`).

<p align="center"><img src="docs/media/shading.gif" alt="The same torus turning, drawn with flat, smooth, normals and pbr shading side by side"></p>

**Physically based shading** (`-shade pbr`, key `4`): gold, copper and blue plastic in the built-in photo studio, from polished on the left to dull on the right. Metals mirror their surroundings in their own color and have no other. Plastic scatters light in its color and mirrors a little of it in white. The rougher a surface is, the more the lamps blur, until only a gradient is left of them.

<p align="center"><img src="docs/media/materials.png" alt="Three rows of six spheres: gold, copper and blue plastic. The left ones mirror the lamps of a studio sharply, toward the right the reflections blur and vanish"></p>

The same torus with both: smooth shading gives everything the same highlight, so glazed tiles and steel look like paint. With pbr shading the MTL file makes the difference, `Pr 0.25` for the tiles, `Pm 1` and `Pr 0.3` for the steel.

<p align="center"><img src="docs/media/pbr.gif" alt="Two copies of a turning torus, one half terracotta tiles, the other studded steel. On the left it looks painted, on the right the tiles shine like glaze and the steel mirrors light and dark parts of a room"></p>

**Sky** (`-sun 40` to `-sun -4`, with `-shadows -floor`): the sun goes down behind a torus of brass and comes up again. The sky is computed, not painted: the lower the sun, the longer the way of its light through the air, and the more of the blue gets lost on it. The shadow gets longer, with the light that shines through the holes.

<p align="center"><img src="docs/media/sky.gif" alt="A brass torus full of round holes on a plain under a clear sky. The sun sinks behind it, the sky turns from blue to orange and pink, and the dotted shadow of the torus stretches toward the viewer, then everything runs backwards"></p>

**Panoramas** (`-env photo.hdr -shadows -floor`): the same material spheres and torus, put into a photo of Venice. The light, the reflections and the ground they stand on come from the panorama. Its sun is found and taken out, and shines as a directional light instead, so that it casts shadows that lie the same way as the real ones.

<p align="center"><img src="docs/media/panorama.jpg" alt="Two pictures of a sunny square at a canal: on the left rows of gold, copper and blue plastic spheres, the polished ones mirror the houses, on the right a brass torus full of holes. Both throw their shadows onto the pavement of the photo"></p>

<p align="center"><sub>The panorama is <a href="https://polyhaven.com/a/san_giuseppe_bridge">San Giuseppe Bridge</a> from Poly Haven (<a href="https://polyhaven.com/license">CC0</a>).</sub></p>

**Texture filtering** on a checkerboard that reaches into the distance (`-filter nearest|bilinear|trilinear|anisotropic`), OpenRast's own pixels without scaling. Far away many texels fall into one pixel: nearest and bilinear pick a few of them and the checkers turn into moiré, trilinear reads a smaller mip level where they are already averaged. But a pixel there covers a long, thin strip of the texture, and trilinear picks its level for the long side, so it blurs the checkers across too. Anisotropic filtering takes several samples along the strip, each from a sharper level, and keeps them.

<p align="center"><img src="docs/media/filtering.png" alt="A checkerboard plane with nearest, bilinear, trilinear and anisotropic filtering; the first two show moiré in the distance, trilinear blurs it to gray, anisotropic keeps the checkers sharp much farther"></p>

**Anti-aliasing** (`-msaa 4`): where the tubes of the knot cross, every pixel scaled up three times. Without MSAA a pixel takes the color of whatever covers its center; with it, of 4 samples at the corners of a rotated square, so edges get in-between shades.

<p align="center"><img src="docs/media/msaa.png" alt="A close-up of crossing tubes of the knot, on the left with stair-stepped edges, on the right with smooth edges from 4x MSAA"></p>

**Shadows** (`-lights sun -shadows -floor`): the sun stays where it is while the camera turns. The knot casts its shadow onto the floor and onto itself, where one tube passes over another.

<p align="center"><img src="docs/media/shadows.gif" alt="The knot standing on a gray floor, lit by a sun from above; its shadow lies on the floor and the upper tubes shadow the lower ones while the camera circles around"></p>

**Normal maps** (`-normalmaps on|off`, key `n`): the generated bumpy torus without and with them, lit by the sun while the camera circles. The tiles come from a gray height map, the rivets from an RGB normal map; the geometry is the same smooth torus in both.

<p align="center"><img src="docs/media/normalmaps.gif" alt="Two copies of a torus with terracotta tiles on one half and steel rivets on the other. On the left the surface is smooth, on the right the tiles have beveled edges and the rivets bulge out, catching the sunlight as the camera circles"></p>

**Cutouts** (`map_d` in MTL files, `alphaMode` `MASK` in glTF): the generated lattice torus is one smooth torus whose texture has round holes. Through them you see its inside and the floor, and the sun shines through them onto the floor.

<p align="center"><img src="docs/media/cutouts.gif" alt="A brass torus full of round holes standing on a gray floor while the camera circles. Its inside shows through the holes, and its shadow on the floor is dotted with spots of sunlight that came through them"></p>

`make media` renders all of these with `build/openrast` (`scripts/make_readme_media.sh` and `scripts/make_bench_chart.py`), the one with the panorama when `PANORAMA` names the photo's `.hdr` file.

## Current limitations

JPEG textures with arithmetic coding, 12-bit samples or the lossless mode are not supported. Flat and smooth shading only use the color, the texture, an alpha mask for cutouts and the bump or normal map of a material: how metallic or rough it is and whether it glows shows in pbr shading. There, polished surfaces mirror the environment but not each other: where something else is in the way they only take on its color. Soft shadows and bounced light are computed for a grid of at most 64 points along the longest side of the model. Folds smaller than its cells stay bright without an occlusion map, a little light gets around the edges of walls that have no thickness, and both are only up to date again a moment after the light has changed. A panorama is a picture without depth: on its ground (`-floor`) things that stand up close to where it was taken look flattened, and clouds are only in photos, the computed sky is clear. Nothing see-through blends with what is behind it (MTL `d` and `Tr` and glTF's `BLEND` draw solid). Of glTF files, animations, skins and morph targets are left out (a model shows as it is without them), and so are points and lines, the extensions for clear coat, glass, cloth and other special materials, and Draco or meshopt compressed meshes, which fail with a message saying so; textures of one material that use different texture coordinates all get those of the first one. Shadows come from one directional light and have hard edges, softened only over about a texel of the map. Only one model can be shown at a time (in the viewer with an optional floor or ground). The build needs an AVX2/FMA CPU, the window needs GTK4. The rasterizer is still being developed, so output and performance may change.

## Build requirements

- Linux
- CMake 3.20 or newer
- Ninja
- A C++17-capable compiler: GCC or Clang
- A CPU with AVX2 and FMA3 support
- Optional, for the interactive window: GTK4 development headers and `pkg-config`. Without them the build
  leaves out `-gtk` and says so; rendering to an image, the benchmark and the tests work the same.
- Optional, for `make compare`: the EGL and OpenGL headers and Mesa (`libegl-dev libgl-dev libopengl-dev libegl-mesa0 libgl1-mesa-dri`).
- Optional, for `make docs`: Doxygen and Graphviz (`doxygen graphviz`).

On Debian or Ubuntu, install the build dependencies with:

```sh
sudo apt install build-essential cmake ninja-build pkg-config libgtk-4-dev
```

## Build

A ready-built program for Linux x86-64 with a few test models is on the [releases page](https://github.com/Dogwalker-kryt/OpenRast/releases); `make release` builds the same zip. To build it yourself:

```sh
git clone https://github.com/Dogwalker-kryt/OpenRast.git
cd OpenRast
make
```

The Makefile is a thin wrapper around CMake. You can also call CMake directly:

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
| `make models` | Generate the test models (torus, cube, 100k and 400k triangle knots, a textured torus, a checkerboard plane, a torus with normal maps, one full of holes, spheres of gold, copper and plastic, and a room with colored walls) into `models/`. |
| `make asan` | Build with AddressSanitizer and UBSan into `build-asan/`; run the tests there with `build-asan/openrast_tests`. |
| `make fuzz` | Build the libFuzzer targets with Clang into `build-fuzz/` and run one (`FUZZER=image`, `model` or `gltf`, `FUZZ_TIME` seconds). |
| `make compare` | Render the test models with OpenRast and with Mesa's llvmpipe: check that the images match, then time both (`QUICK=1` for a short run). See [bench/RESULTS.md](bench/RESULTS.md). |
| `make docs` | Generate the API reference with Doxygen into `build-docs/html/`. See [Documentation](#documentation). |
| `make media` | Render the animations and pictures of this README into `docs/media/` (needs `ffmpeg`; the window recording also `xvfb`, `xdotool` and `openbox`). |
| `make release` | Build the release zip into `dist/`: the program for any x86-64 CPU with AVX2 and FMA, test models and a readme. Pushing a `v*` tag builds it in CI and publishes it as a GitHub release with that version's notes from [CHANGELOG.md](CHANGELOG.md). |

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

Open the interactive viewer for a model (`make gtk` does the same with a generated test model):

```sh
./build/openrast -gtk -model model.obj
```

glTF files open the same way: `-model scene.gltf` or `-model scene.glb`.

<p align="center"><img src="docs/media/viewer.gif" alt="The GTK window with a 102,400 triangle knot: it turns, switches to normals shading and back, is dragged around and zoomed in"></p>

The model spins until you drag it. The window title shows the shading mode, the texture filter (for textured models), culling, MSAA, the lights and shadows, FPS, the rasterizer's own time per frame and the triangle count. Close the window, press `q` or press Ctrl+C in the terminal to quit; a summary is printed on exit.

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
| `e` | In pbr shading: next environment (studio, sky, the file of `-env`) |
| `b` | In pbr shading: the environment behind the model (off, sharp, blurred) |
| `←` `→` | In pbr shading: turn the environment |
| `↑` `↓` | In pbr shading: the sun of the sky up or down |
| `+` `-` | In pbr shading: brighter or darker by a third of a stop |
| `o` | In pbr shading: toggle soft shadows |
| `i` | In pbr shading: toggle bounced light |
| `g` | In pbr shading: toggle the glow around very bright things |
| `r` | Reset the camera |
| `p` | Save a screenshot, `openrast-<date>-<time>.png` in the working directory |
| `q`, `Esc` | Quit |

Render a single frame to a PNG file without a window:

```sh
./build/openrast -model model.obj -w 1920 -h 1080 -shade flat -png model.png
```

Benchmark without a window. This renders N frames during one full camera turn and prints average, median, min, max and p99 frame times plus triangles per second:

```sh
./build/openrast -model model.obj -bench 200
./build/openrast -model model.obj -w 1920 -h 1080 -threads 1 -bench 100
```

Without `-model` the built-in triangle demo is drawn instead.

### Command-line options

| Option | Alias | Description |
| --- | --- | --- |
| `-model <path>` | `-obj <path>` | Load and render a model instead of the demo: Wavefront `.obj`, or glTF 2.0 `.gltf` or `.glb`. |
| `-gtk` | — | Open the interactive window. |
| `-png <path>` | — | Write the rendered framebuffer to a PNG file (after the window closes, with `-gtk`). |
| `-ppm <path>` | — | The same as a binary PPM (P6) file. |
| `-width <pixels>` | `-w <pixels>` | Framebuffer width (default 1000). |
| `-height <pixels>` | `-h <pixels>` | Framebuffer height (default 500). |
| `-shade <mode>` | — | `flat`, `smooth`, `normals` or `pbr` (default `smooth`, or `pbr` with one of the next ten options). |
| `-env <what>` | — | pbr: the light from all around: `studio` (a built-in photo studio, the default), `sky` (computed, with a sun), or a Radiance `.hdr` panorama 360° wide and 180° high. A sun in that becomes a light of its own. |
| `-sun <degrees>` | — | pbr: `-env sky` with the sun this high above the horizon, from -18 (night) to 90 (default 35). |
| `-envturn <degrees>` | — | pbr: turn the environment around the model, with its sun, counterclockwise seen from above. |
| `-background <mode>` | — | pbr: the environment behind the model: `off`, `sharp` or `blurred` (default `sharp` with `-env` or `-sun`, else `off`). |
| `-exposure <factor>` | — | pbr: all light times this, 0.001 to 1000 (default 1). |
| `-metallic <0-1>` | — | pbr: how metallic all materials are, instead of what they say; their maps still vary it. |
| `-roughness <0-1>` | — | pbr: the same for the roughness, from polished (0) to dull (1). |
| `-softshadows <on\|off\|directions>` | — | pbr: soft shadows in the light from all around, looked at from 256 directions or as many as you say, 16 to 4096. More make them smoother and take longer (default `on`). |
| `-bounces <n>` | — | pbr: how often light goes on from one surface to the next, up to 64, 0 = never (default 4). Only together with soft shadows. |
| `-glow <on\|off\|0-1>` | — | pbr: what is brighter than white shines onto the picture around it. A number says with how much of its light (default `on`, which is 0.2). |
| `-filter <mode>` | — | Texture filter: `nearest`, `bilinear`, `trilinear` or `anisotropic` (default `trilinear`). |
| `-cull [auto\|on\|off]` | — | Leave out triangles that face away: those that can't be seen, which are the backs of closed models from outside and those of one-sided glTF materials (`auto`, the default), all of them (`on`, also without a value; open models get holes), or none. |
| `-msaa <samples>` | — | `1` or `4` samples per pixel; 4 smooths the edges (default 1). |
| `-normalmaps <on\|off>` | — | Use the bump and normal maps of the materials in smooth and pbr shading (default `on`). |
| `-lights <preset>` | — | `camera` (one light that moves with the camera, the default), `sun` (one white light high up in the world) or `studio` (a warm key, a cool fill and a rim light). For pbr shading also `none`, which is its default: the sun of the environment always shines, when it has one. Next to other lights the environment is half as bright. |
| `-shadows` | — | The first light casts shadows. In pbr shading that is the sun of the environment; when it has none and there are no lights either, this turns on `-lights sun`. |
| `-floor` | — | A floor under the model that catches the shadows. With a background the model stands on its ground instead. |
| `-threads <n>` | — | Render threads, 0 = one per CPU core the program may use (default 0): with `taskset` or in a container with a CPU limit that can be fewer than the machine has. |
| `-bench <frames>` | — | Render the given number of frames headlessly while the camera turns once, then print frame-time statistics. |
| `-yaw <degrees>` | — | Turn the camera around the model (default 34.4). |
| `-pitch <degrees>` | — | Look from above (positive) or below (negative), up to 88.8 (default 20.1). |
| `-zoom <factor>` | — | Multiply the camera distance the model is fitted at; below 1 moves closer (default 1). |
| `-depth` | `-z` | Depth buffer for the demo triangles; models always use one. |
| `-help` | — | Print the options and window controls. |

The GTK window requires a graphical session; images can be written without opening one. A 1080p frame takes about 100 ms to encode as PNG, which is about as long as libpng with zlib's default level takes and gives files of about the same size.

### Performance

Average frame times of `make bench` on an AMD Ryzen AI 9 HX 370 (12 cores, 24 threads), smooth shading, including clearing the buffers. The single-threaded runs are pinned to one of the fast cores (`taskset -c 2`):

| Model | Size | 1 thread | 12 threads |
| --- | --- | --- | --- |
| knot, 102k triangles | 1000 × 500 | 4.2 ms | 0.9 ms |
| knot, 410k triangles | 1000 × 500 | 10.7 ms | 2.3 ms |
| knot, 410k triangles | 1920 × 1080 | 17.2 ms | 3.6 ms |
| torus, 2.3k triangles | 1920 × 1080 | 2.3 ms | 0.6 ms |
| textured torus, 4.1k triangles, bilinear | 1920 × 1080 | 4.9 ms | 1.0 ms |
| textured torus, 4.1k triangles, trilinear | 1920 × 1080 | 7.3 ms | 1.3 ms |

Texture sampling costs about as much per pixel as the rest of the pipeline together: at 1080p a textured surface with trilinear filtering takes roughly three times as long as a plain one. Anisotropic filtering takes more samples only where a surface is seen at an angle: a frame of the textured torus at 1080p takes about 1.3 times as long as with trilinear, the checkerboard of the filter picture above (1280 × 720) about 1.7 times and the bumpy torus, whose normal map gets filtered the same way, about 1.6 times (4 cores of a cloud VM).

Many small meshes in separate `render_mesh()` calls cost about 12 µs per call for a 12-triangle cube at 1280 × 720 on 4 threads, about as much as on one thread; a scene of 200 such objects adds about 2.4 ms. With MSAA a call costs about 21 µs.

Loading the 410k triangle knot (a 15 MB OBJ file) takes about 150 ms on one core of a cloud VM: 30 ms to parse it and 120 ms for `mesh_build()`, which triangulates, makes the winding consistent, computes the normals and merges the corners into render vertices. The program peaks at about 100 MB while it loads. Images are decoded and get their mip levels on all cores: Sponza from the [glTF sample models](https://github.com/KhronosGroup/glTF-Sample-Assets) (262k triangles, 69 images with 71 million pixels) loads in about 0.5 s on 4 cores of the same VM and in 1.3 s on one.

With `-msaa 4` a frame takes about 1.4 to 1.7 times as long (measured at 1280 × 720 on 4 cores of a cloud VM, the three models above): every sample is depth tested and stored, but shaded only once per pixel, tiles nothing is drawn into never touch their samples, and blocks of 8 × 8 pixels that lie entirely inside or outside a triangle skip the per-sample edge tests.

Shadows add about 3 ms to a frame of the 102k triangle knot and about 2 ms to the textured torus on a floor (1280 × 720, 4 cores of the same VM, 5.7 → 8.9 ms and 3.6 → 5.4 ms): the shadow map (1024 × 1024 for this view) is drawn from the light every frame, depth only, and every pixel reads 4 of its texels. The map skips the back faces of closed surfaces, which never cast a shadow of their own. Several colored lights cost more per pixel than the default single white light, which has its own fast path: with the three lights of `studio` a frame of the knot takes about 1.3 to 1.4 times as long, of the textured torus about 1.2 times.

A normal map costs about as much as a second texture: every pixel samples it with the same filter. The bumpy torus at 1280 × 720 takes 11.0 instead of 6.4 ms on one core and 3.9 instead of 2.8 ms on 4 cores.

Physically based shading takes about twice as long as smooth shading: at 1280 × 720 on 4 cores of the same VM 9.4 instead of 4.3 ms for the 102k triangle knot, 4.9 instead of 2.7 ms for the textured torus and 8.2 instead of 4.9 ms for the bumpy torus. For the first frame the built-in studio is blurred for every roughness, once, which takes about 30 ms; an `.hdr` panorama of 2048 × 1024 pixels takes about 0.1 s to load. The sky takes about 35 ms to compute, so the sun follows the arrow keys. Showing the environment behind the model adds about 2.5 ms to a frame, with and without MSAA, and its ground with the shadow another 1.5 ms. The glow takes about 1 ms where something is bright enough for it, else 0.2 ms.

### Compared with Mesa llvmpipe

[llvmpipe](https://docs.mesa3d.org/drivers/llvmpipe.html) is Mesa's software OpenGL driver: it JIT-compiles shaders with LLVM and renders on all cores. `make compare` renders the same mesh with the same matrices, light, shading formula, buffers and texture mip levels with both, checks that the images match and times one camera turn.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/benchmark-dark.svg">
  <img src="docs/media/benchmark-light.svg" alt="Bar chart: how many times faster OpenRast renders than llvmpipe at 1920 × 1080. On a 4-core Xeon virtual machine 1.3× to 3.5× with one thread and 1.5× to 4.9× with all cores; on a 12-core Ryzen AI 9 HX 370 laptop 1.4× to 3.4× with one thread and 1.9× to 7.9× with all cores. The lead is largest on the 100k and 400k triangle knots.">
</picture>

Median frame times on a 4-core virtual machine (Intel Xeon, 2.1 GHz), smooth shading, OpenRast / llvmpipe:

| Scene | Size | 1 thread | 4 threads |
| --- | --- | --- | --- |
| torus, 2.3k triangles | 1920 × 1080 | 4.2 / 6.8 ms (**1.6×**) | 2.1 / 3.5 ms (**1.7×**) |
| textured torus, 4.1k triangles | 1920 × 1080 | 11.3 / 14.2 ms (**1.3×**) | 3.8 / 5.8 ms (**1.5×**) |
| knot, 102k triangles | 1920 × 1080 | 13.7 / 41.1 ms (**3.0×**) | 5.4 / 26.4 ms (**4.9×**) |
| knot, 410k triangles | 1920 × 1080 | 31.1 / 107.7 ms (**3.5×**) | 12.6 / 46.9 ms (**3.7×**) |
| textured torus, close-up | 3840 × 2160 | 132.9 / 135.0 ms (**1.0×**) | 39.6 / 46.4 ms (**1.2×**) |

OpenRast is faster in 33 of the 34 configurations: by 2.2× to 6.2× on the big meshes, where llvmpipe transforms the vertices on one thread, and by 1.2× to 1.7× where the time goes into the pixels. In the last one, a textured close-up in 4K on one thread, both are level within 2 %; textures are where the two are closest. Method, all results and caveats: [bench/RESULTS.md](bench/RESULTS.md).

## Documentation

- **[docs/architecture.md](docs/architecture.md)** follows a model from the `.obj` or glTF file to the finished image: loading, the vertex stage, clipping, exact rasterization, shading, textures, the sky, soft shadows and bounced light, the background and the threads, with the file and function for each step.
- **API reference**: `make docs` generates it from the comments in the code into `build-docs/html/index.html` (needs `doxygen` and `graphviz`). Its start page, [docs/api.md](docs/api.md), says where to begin and shows how to render a model with the classes directly. CI builds it on every push and keeps the HTML as the `api-reference` artifact of the run.
- **[bench/RESULTS.md](bench/RESULTS.md)**: OpenRast compared with Mesa's llvmpipe.

## Tests

```sh
make test
```

GitHub Actions (`.github/workflows/ci.yml`) builds with GCC and Clang and runs the tests on every push, again under AddressSanitizer and UBSan without GTK, fuzzes the three targets for a minute each, builds the API reference, installs the library and builds the example against it, and checks that OpenRast draws the same images as Mesa's llvmpipe (see [Compared with llvmpipe](#compared-with-mesa-llvmpipe)).

The tests check, among other things, that randomly jittered triangle grids and fans around a shared vertex cover every pixel exactly once (on both the float and the double path), and every MSAA sample too, that interpolation is perspective-correct, that mesh building fixes mixed winding and keeps inside-out meshes inside out, that a floor reaching behind the camera is clipped correctly, and that every thread count renders bit-for-bit the same color and depth as one thread, with and without MSAA. For MSAA they also check that a pixel whose center is covered gets exactly the color it gets without MSAA, that a pixel with only its outer samples covered never takes its color from outside the triangle, that the resolve mixes exactly k / 4 of a color, and that a mesh drawn in two calls gives the same image as drawn in one.

For textures they check the per-pixel derivatives against finite differences, mip levels against an exact area average, every sampler against a reference implementation, for textures that repeat, end or get mirrored at their edges and for blocky ones, that these look like textures with everything past the edges in their image and like squares drawn with 64 samples per pixel, that clipped triangles carry their texture coordinates like unclipped ones and that a texture shows up the right way round. Through the hole of a cutout in front of another surface they have to see exactly the pixels and depths of that surface alone, with every shading, filter and MSAA setting, though the cutout comes first; and its solid part has to look exactly like a surface that isn't a cutout. With MSAA each pixel on the edge of a hole has to show exactly the share of its samples that lie on either side, and the slopes the samplers give for that are checked for every filter. Its shadow map has to be empty in the hole, and a closed box with a cutout lid has to let the light through onto the inside of its floor. The image decoders are tested on 97 generated files covering every PNG color type, bit depth, filter and compression mode, TGA and PNM variants, and 29 JPEGs (eight chroma subsamplings, progressive and custom scan scripts, restart intervals, 16 bit quantization tables, gray, RGB, CMYK and YCCK) that have to decode to exactly the pixels of libjpeg-turbo. Truncated and randomly corrupted files have to fail cleanly, and JPEGs patched to use unsupported or invalid features (arithmetic coding, lossless, 12 bit, fractional subsampling, an over-subscribed Huffman table, ...) have to fail with the right reason. `scripts/gen_image_fixtures.py` regenerates them; the JPEG part compiles `scripts/jpeg_fixture_tool.c` and needs the libjpeg-turbo headers (`libjpeg-turbo8-dev`). Deflate has to give back data that takes every path of the compressor (long runs, matches at the far end of the window, stored block limits, blocks of different kinds after each other) and has to compress it to about what zlib does, and encoded PNGs have to have well-formed chunks, decode to the same pixels and between them use all five row filters. The OBJ parser has to read 50,000 numbers to exactly the float `strtof()` gives (random ones, what exporters write, and decimals right next to the halfway point between two floats), lines of every length across the blocks it reads, and the same numbers in a locale with a decimal comma.

Leaving out hidden back faces must not change what a picture shows: closed models have to cover the same pixels with and without them, from every side and with every shading, and the picture has to be the same to the bit from inside, where the near plane cuts a model open, and through the holes of cutouts. Models with closed and open parts may only lose the backs of the closed ones, sheets back to back and parts turned inside out none. One-sided materials have to show the side the file calls the front, whatever their normals and neighbours say. A matrix that mirrors has to give the picture of a mirrored model, with its normal maps and shadows.

For physically based shading a second version of the shader, written from the formulas in double precision, has to give the same colors for random materials, lights and views, and the table of how much light rough surfaces mirror has to match a sum over directions. White surfaces in white surroundings have to be invisible, however rough or metallic they are: they have to give back exactly the light they get. The pictures with one light each have to add up to the picture with all of them. Blurred environments are compared with the integrals they stand for, for every roughness, and what is on the right in an `.hdr` panorama has to be mirrored on the right.

Soft shadows are compared with formulas where there are some, and with rays followed one by one where there are none: the shadow of a sphere on the ground, what a glowing square gives a floor and the ground, up close and far away (Lambert's formula), sunlight that a colored floor throws onto the plate above it, folds, plates with holes. In a closed room whose walls all glow, every place on them has to be as bright as a formula says, and look like a room without walls in light of that brightness. Nothing may change where nothing is in the way, a floor has to look the same whether it is a mesh of its own, a part of the model or the ground of a panorama, and all of it has to come out bit for bit the same with any number of threads, however the work is split up.

Every pixel of a background has to show the light from where it looks, computed in double precision: the panorama, the ground with a shadow worked out on paper, and the discs of the lights, on one thread and on several. Behind meshes it has to fill exactly the samples none of them covers. A sun put into a panorama has to come out of it again with the same light, direction and size. The sky is compared with light that was followed on 400,000 random paths per direction through the same air: it has to be within 1.5 to 4.5 % of that on average, with a high and with a low sun. Sky, sun and ground have to be one scene, a surface like the ground in their light looks like the ground in the picture.

The glow of a single pixel has to have the shape of the bell curves it stands for, computed in double precision, in the middle of a picture and at its edges. Mirrored and turned pictures have to glow the same way, a lamp that covers a quarter of a pixel's samples has to give a quarter of the light, and where nothing is too bright a picture has to stay the same to the bit, whatever colors it has.

The glTF loader is tested on files the tests build in memory, as `.gltf` with data URIs and as `.glb`: every component type, interleaved, sparse and quantized accessors, node transforms that turn, scale and mirror, strips and fans, instancing, one- and two-sided materials, materials with embedded PNG textures for everything they can say, texture transforms, texture coordinate sets, normal maps and alpha modes, the scene to show, and about 45 broken files that each have to fail with the right reason, from a cut-off `.glb` to an index past the vertices. A cube read from glTF and from OBJ has to give the same render mesh. Its JSON parser is tested on values, escapes, numbers beyond a double, nesting depth and the line and column of errors.

### Fuzzing

Three [libFuzzer](https://llvm.org/docs/LibFuzzer.html) targets in `tests/fuzz/` feed random input to everything that reads files, with AddressSanitizer and UBSan: `image` runs the PNG, JPEG, TGA, PNM and `.hdr` decoders, builds mipmaps of what they decode and sends it through the PNG encoder and back, and checks that deflate gives back the input whatever it is, `model` parses an OBJ and an MTL file, builds the mesh and renders it with every shading mode, with and without culling and MSAA, from near and far, with every lighting preset, with shadow maps of odd sizes, with soft shadows and bounced light, in front of a panorama with and without a ground, with bump maps read as heights and as normals and with cutouts, and `gltf` reads a `.gltf` or `.glb` file, which the dictionary `tests/fuzz/gltf.dict` helps it put together, builds the mesh and renders it the same ways. They need Clang and its runtime libraries (`clang` and `libclang-rt-18-dev` on Ubuntu 24.04):

```sh
make fuzz FUZZER=model FUZZ_TIME=600
```

The seeds come from the test data (`tests/fuzz/make_seeds.py`), what the fuzzer learns stays in `build-fuzz/corpus-<name>/` for the next run, and inputs that crash are written to `build-fuzz/`. Fixed so far: a face index of `-9223372036854775808` overflowed when it was negated, and coordinates or colors near the float limit made NaN colors that were converted to integers.

## Project layout

```text
docs/
├── architecture.md                 # How a model becomes an image, step by step
├── api.md                          # Start page of the API reference
├── Doxyfile                        # Doxygen settings (make docs)
└── media/                          # The README's animations and pictures (make media)
examples/
├── render_obj.cpp                  # OpenRast as a library: an OBJ or glTF model into a PNG image
└── consumer/                       # A separate CMake project that uses the installed library
cmake/                              # Templates for the CMake package, pkg-config file and version header
bench/
├── compare_llvmpipe.cpp            # The same frames with OpenRast and with Mesa llvmpipe: image check and timing
├── run_compare.sh                  # Runs the check and every configuration of RESULTS.md (make compare)
├── report.py                       # Turns the timings into the tables of RESULTS.md
└── RESULTS.md                      # OpenRast vs. llvmpipe: method and results
scripts/
├── gen_test_models.py              # Generates the test OBJ models
├── gen_image_fixtures.py           # Generates the image decoder test files
├── jpeg_fixture_tool.c             # libjpeg-turbo helper the generator compiles for the JPEG files
├── idct_bound.py                   # Input limits of the 32 bit JPEG inverse DCT
├── make_readme_media.sh            # Renders the README's animations and pictures with OpenRast
├── package_release.sh              # Builds the release zip (make release)
└── make_bench_chart.py             # Draws the README's benchmark chart
tests/
├── test_main.cpp                   # Unit tests (make test): rasterization, mesh, clipping, threads
├── test_image.cpp                  # Image decoder tests
├── test_texture.cpp                # Texture, sampler and material tests
├── test_samplers.cpp               # What textures show past their edges, blocky texels
├── test_lighting.cpp               # Lights and shadow tests
├── test_normal_map.cpp             # Normal map tests: mtl, height maps, tangents, shading
├── test_materials.cpp              # How metallic and rough MTL materials are, their maps, and what meshes keep of it
├── test_environment.cpp            # .hdr decoder and environment tests
├── test_background.cpp             # Panoramas, and what is behind the meshes
├── test_glow.cpp                   # The glow around what is too bright for the screen
├── test_sky.cpp                    # The computed sky and its sun
├── test_culling.cpp                # Which back faces are left out, and that nobody sees it
├── test_pbr.cpp                    # Physically based shading tests
├── test_soft_shadows.cpp           # Soft shadows and the light that surfaces give each other
├── test_thread_pool.cpp            # Exceptions in threads, counting the CPUs
├── test_obj.cpp                    # OBJ parser tests: numbers, lines, faces, locales
├── test_gltf.cpp                   # JSON and glTF tests on files built in memory
├── fuzz/                           # libFuzzer targets (make fuzz) and their seeds
└── data/                           # Test images and materials
src/
├── openrast.hpp                    # The library's one header to include
├── application.hpp                 # Application state, model loading, frame rendering, benchmark
├── main.cpp                        # CLI parsing and application startup
├── cpu_check.cpp                   # Stops the program with a message on CPUs without AVX2 or FMA
├── gtkui/                          # GTK4 window, input handling and real-time loop
├── obj_parser/                     # Wavefront OBJ loader
├── gltf/                           # glTF 2.0 loader (.gltf, .glb) and its JSON parser
├── image/                          # PNG, JPEG, TGA, PNM and .hdr decoders, inflate; PNG encoder, deflate
├── render/
│   ├── mesh.*                      # Model -> render mesh: triangulation, normals, winding, materials, dedupe
│   ├── material.*                  # MTL parsing, finding and loading the textures
│   ├── texture.*                   # Mipmapped textures
│   ├── texture_sample.hpp          # AVX2 nearest, bilinear, trilinear and anisotropic sampling
│   ├── camera.hpp                  # Orbit camera, view and projection matrices
│   ├── lighting.*                  # Lights, ambient light and the lighting presets
│   ├── normal_map.*                # Bump and normal maps into the normal maps the shaders read
│   ├── surface_map.*               # Metallic, roughness and occlusion maps into one image
│   ├── image_jobs.hpp              # Makes the images of a model side by side
│   ├── environment.*               # Light from all around: blurring it for every roughness, the built-in studio
│   ├── environment_sample.hpp      # Looking up 8 directions in it
│   ├── panorama.*                  # Pictures of everything around: computing them, taking the sun out
│   ├── panorama_sample.hpp         # Looking up 8 directions in one
│   ├── sky.*                       # The computed sky and its sun
│   ├── shadow_map.*                # Shadow maps: aiming one at the scene
│   ├── soft_shadows.*              # Soft shadows in the light from all around
│   ├── soft_bounces.cpp            # The light that surfaces give each other
│   ├── soft_shadows_sample.hpp     # Looking up 8 places in both
│   ├── soft_shadows_detail.hpp     # What the two .cpp files share
│   ├── shading.hpp                 # Lights in view space, shadow lookups and the per-pixel shaders
│   ├── pbr.*                       # The physically based shader
│   ├── glow.*                      # The glow around what is too bright for the screen
│   ├── srgb.hpp, lanes.hpp         # Small AVX2 helpers: sRGB and linear colors, lane masks
│   ├── renderer.*                  # renderer_t: setting up a frame, picking the shader
│   ├── renderer_detail.hpp         # Vertex stage, clipping, tile binning and drawing
│   ├── renderer_textured*.cpp      # The textured draws, compiled in parallel with renderer.cpp
│   ├── renderer_pbr.cpp            # The physically based draws, compiled in parallel too
│   ├── thread_pool.*               # Persistent worker threads
│   └── cpus.*                      # How many CPUs the process may use
└── rasterizer/
    ├── Framebuffer/                # Framebuffer, depth buffer and PPM writing
    ├── simd/                       # AVX2 triangle fill (exact edge functions, depth, varyings)
    ├── boundingbox/                # Triangle bounds
    ├── math/                       # Small math helpers and 4x4 matrices
    ├── vector/                     # Vector and triangle types/utilities
    └── openrast_rasterizer.hpp     # Line and demo triangle rasterization
```

## Development direction

Possible next steps: blended transparency, loading more than one model, and runtime CPU-feature dispatch for portable binaries. These are ideas for future work, not features available in the current build.

## Contributing

Bug reports, focused fixes, and small feature contributions are welcome. Please open an issue to discuss larger changes before submitting a pull request. Include build steps and a concise description of how a rendering change was tested.

## License

It's licensed under the GPL-3.0 licence

## Project links

- [Source repository](https://github.com/Dogwalker-kryt/OpenRast)
- [Report a bug or request a feature](https://github.com/Dogwalker-kryt/OpenRast/issues)
