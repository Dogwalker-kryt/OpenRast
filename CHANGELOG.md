# Changelog

Each version's section is also the text of its GitHub release.

## Unreleased

### Added

- Physically based shading, `-shade pbr` or `4` in the viewer, `SHADE_PBR` in the library: a surface is its color, how
  metallic and how rough it is, and gets its light from all around. Metals mirror their surroundings in their color,
  plastic a little of them in white, and the rougher a surface is the more they blur (GGX microfacets, with the light
  that bounces between them). It works in linear light and squeezes bright colors into what a screen can show at the end
  (the PBR neutral tone mapper of the Khronos group). A frame takes 1.6 to 1.8 times as long as with smooth shading
- The surroundings are a photo studio with three lamps that is built in, any panorama in a Radiance `.hdr` file
  (`-env sky.hdr`, `environment_load()`), or in the library a function (`environment_build()`). `-exposure` or `+` and
  `-` make everything brighter or darker. Directional lights and their shadow come on top; `-lights none` is the
  default there
- A computed sky as the surroundings, `-env sky` and `sky_build()`: the light of the sun, scattered by air, haze and ozone
  once and more than once around a round earth, compared with random light paths through the same air. `-sun` or the
  arrow keys up and down set how high the sun is, from noon to sunset and dusk; it is a light of its own that casts shadows.
  It takes about 35 ms to compute
- The environment behind the model: `-background sharp|blurred` or `b` in the viewer, `renderer_t::render_background()` in the
  library, on by default with `-env`. With `-floor` the model stands on the ground of the sky or the photo and throws
  its shadow onto it. It is only drawn where no mesh is, smooth outlines with MSAA included, and adds about 1 ms to a
  frame of 1280 × 720 on 4 cores
- Pictures for any page: `-background transparent` writes a `-png` or `-webp` with alpha. Smooth edges, glass, the shadows on the floor and
  the glow let through as much of what is behind them as they should. `-background white`, `black` or a color like `ff8800` puts
  the model on a page of that color, in the window too, and of its floor only the shadows can be seen there. They fade away
  toward the borders, so that nobody sees where the picture ends (`ground_t::fade`). In the library
  `picture_with_alpha()` makes such a picture out of the ones in front of black and white, `png_write()` writes it with
  `IMAGE_WITH_ALPHA`, and `renderer_t::render_plain_background()` draws the shadows on a page
- Turntables: `-turntable [seconds]` makes the `-png` or `-webp` an animated one that goes on and on. The camera goes once around the model
  meanwhile (`-turns`, `-fps`) and an animation plays a whole number of times, so there is no jump at the end. It works with a
  transparent background too. In the library `png_animation_t` writes animated PNGs, compressed on all cores
- A sun in an `.hdr` panorama is found and becomes a directional light (`panorama_take_sun()`), so photos give shadows that lie
  like the real ones in the picture and have edges as soft as those
- The edges of shadows get softer the farther away what casts them is, as in the light of the real sun: sharp at the foot of a
  pole, soft at its top. `directional_light_t::disc` says how big a light looks in the sky, and `shadow_map_t::disc` can change
  that for the shadows alone. A frame with shadows takes 7 % longer on average than with the hard edges before, at most 19 %
- Soft shadows in the light from all around, with every pbr picture: it gets darker in folds, between the parts of a model,
  under it and on the ground it stands on. The model is looked at from 128 directions, more of them where more light comes
  from, and what is known about a grid of points holds for every camera until the light or the model changes.
  `-softshadows on|off|<directions>`, `o` in the viewer, `soft_shadows_aim()` and `renderer_t::render_soft_shadows()` in the
  library
- Bounced light: what is in the way of the light from all around gives light of its own color instead, 4 times from surface
  to surface. A red wall in the sun makes a white one next to it reddish, and glowing surfaces are lamps. The ground gets
  that light too, also the one in a photo, and gives some of it back. `-bounces <n>`, `i` in the viewer. Both together take
  0.1 to 0.3 seconds on 4 cores for the test models, and the viewer spreads that over several frames
- Glow: what is brighter than white in a pbr picture, a lamp, the sun or a highlight, shines onto the picture around it in its
  own color, as in a camera. `-glow on|off|<0-1>` and `g` in the viewer, where it is on by default;
  `render_settings_t::glow` and `renderer_t::render_glow()` in the library. It adds about 1 ms to a frame of 1280 × 720 on 4
  cores, and nothing changes in a picture without anything that bright
- `-envturn` or the arrow keys left and right turn the surroundings around the model, `e` in the viewer switches between
  the studio, the sky and the file of `-env`
- Materials say how metallic and rough they are, what they give off and where light from all around doesn't get to:
  glTF's metallic-roughness, occlusion and emissive with their textures, `KHR_materials_emissive_strength` and
  `KHR_materials_pbrSpecularGlossiness`; `Pm`, `Pr`, `Ke`, `map_Pm`, `map_Pr` and `map_Ke` in MTL files. MTL files
  without them get the roughness from their highlight (`Ks`, `Ns`, `illum`), and the one Blender wrote into `Ns` comes
  back as it was. `-metallic` and `-roughness` try other values on a whole model
- Naming a model is enough to see it: `openrast model.glb` opens it in the window. With `-png`, `-ppm` or `-bench` it does
  that instead. `-model` still works as before, and `-gtk` says so when there is no display instead of just ending
- The title of the window only shows frames per second while the picture moves. When single frames were drawn, after a key for
  example, it said how many of them there were, `2 fps`
- WebP images, lossy, lossless and with alpha: as textures of OBJ and of glTF models (`EXT_texture_webp`) and with `image_load()`
  in the library. The pixels are exactly those of libwebp and take about as long: 20 to 70 ms for 2048 × 2048 on one core
- WebP output: `-webp <path>` writes the frame as a WebP, with alpha too, and `-turntable` an animated one. `-quality <0-100>` says how
  good it has to look (default 85), 100 is lossless. The encoder is written from scratch: at the same quality its lossy files are
  on average 6 to 12 % smaller than libwebp's, and with alpha 42 to 50 %: errors count as much as they can be seen, and alpha may
  be off by a little where nobody notices it. The lossless ones are about 2 % smaller than libwebp's and 32 % smaller than the
  PNGs. A turntable of 480 × 300 with 75 frames under the sky has 0.5 MB instead of 5.3 MB, one with a transparent background
  0.9 MB instead of 5.9 MB. In the library `webp_encode()`, `webp_write()` and `webp_animation_t` write them
- PNG output: `-png <path>` writes the frame as a PNG, `png_write()` and `png_encode()` do it in the library. The
  encoder and its deflate are written from scratch; on rendered frames the files are about as small as with libpng and
  zlib's default level, and a 1080p frame takes about 100 ms
- `p` in the viewer saves a screenshot, `openrast-<date>-<time>.png` in the working directory
- `examples/render_obj` writes a PNG, or a PPM when the file name ends in `.ppm`, and reads glTF models too
- Anisotropic texture filtering, `-filter anisotropic` or `t` in the viewer: up to 16 trilinear samples along the
  long axis of a pixel's footprint, so textures seen at a grazing angle stay sharp where trilinear blurs them
- glTF 2.0 models: `-model scene.gltf` or `-model scene.glb`, and `mesh_load()` in the library, which picks the
  loader by the file's extension (`gltf_load()` and `gltf_parse()` in `gltf/gltf.hpp` do the glTF part). It reads
  `.gltf` files with their buffers and images next to them or inside as data URIs, and `.glb` files; the meshes of the
  scene with the transforms of their nodes, triangles, strips and fans, every kind of accessor including sparse and
  quantized ones (`KHR_mesh_quantization`), `EXT_mesh_gpu_instancing`, vertex colors, base colors and their textures
  with `KHR_texture_transform`, and normal maps. Every index and offset is checked, so a broken file fails with the
  reason. Of the Khronos sample models, all 126 files of the 58 tried that aren't Draco or meshopt compressed load;
  those fail with a message that says so
- A JSON parser, `json_parse()` in `gltf/json.hpp`, written for the glTF loader
- `-model <path>` names the model to render, for every format; `-obj` stays as another name for it
- A libFuzzer target for glTF files, `make fuzz FUZZER=gltf`, with a dictionary of glTF's names
- Cutouts: leaves, fences and other surfaces with holes in their texture. `map_d` in MTL files gives the alpha (the
  image's alpha, its brightness, or the channel `-imfchan` names), glTF materials with `alphaMode` `MASK` theirs with
  `alphaCutoff`; in the library it is `material_t::alpha_cutoff`. A see-through pixel is left out before its depth is
  written, so whatever is behind shows through in any triangle order; shadow maps and the normals view get the holes
  too. MSAA smooths the edges of the holes like the edges of triangles, with one texture sample per pixel. The smaller
  mip levels of a cutout texture keep about as much of it solid as the full size one (`texture_keep_coverage()`), so
  grass, leaves and fences don't thin out and vanish in the distance. The texels nobody can see, often black or white,
  don't give the others a dark or bright fringe, neither up close nor far away (`texture_keep_colors()`, for what fades as
  well). Triangles without a cutout run their own copy of the pixel loop and are as fast as before
- Glass, smoke and other things that let through what is behind them: `alphaMode` `BLEND` in glTF files with the alphas of
  their textures and vertices, `d` or `Tr` in MTL files, also together with `map_d`. In the library it is
  `material_t::blended` and `material_t::alpha`. Every pixel keeps all layers in front of the nearest solid thing, up to 255,
  and mixes them from the farthest to the nearest. So neither the triangles nor the parts of a model have to be sorted, and
  surfaces that cut through each other look right. With physically based shading light gets mixed, from before the tone
  mapping: a lamp behind glass still shines and glows. Where another mesh or a background can be seen through a mesh, draw
  its solid parts first and the others last (`render_settings_t::parts`)
- Unlit materials, `KHR_materials_unlit` in glTF files and `surface_t::unlit` in the library: scans, labels and painted shadows
  show exactly the colors of their texture, with flat, smooth and physically based shading, whatever light there is. They
  cast shadows and give back light like others, but they don't glow and are no lamps
- Culling that only leaves out what can't be seen, now the default: `-cull auto`, `CULLING_AUTO` in the library. When a model
  is loaded OpenRast finds out which of its connected parts are closed; as long as the camera is outside of them, their back
  faces are hidden and don't get drawn. Frames of closed models are 1.3 to 1.8 times as fast, open ones look as before.
  `-cull on` leaves out all back faces, as `-cull` did and still does, `-cull off` none
- glTF materials only show their front unless they say `doubleSided`, as the specification wants it. In the library it is
  `material_t::one_sided`
- glTF models move: animations of their nodes, skins with any number of bones and morph targets. The window plays them, `k` stops
  them, `,` and `.` go on step by step and `x` plays the next one. `-animation` picks one by its name or number and `-time` the
  moment for a picture. In the library `mesh_load()` fills an `animation_t`, `animation_sample()` gives a `pose_t` for any moment,
  and `renderer_t::pose_mesh()` puts the mesh into it on all threads, which takes 0.1 ms for a robot with 34,000 vertices.
  Without them models used to show unbent, some in pieces; now they are at least in the pose the file has them in
- Models that move have soft shadows and bounced light in every frame, `SOFT_SHADOWS_QUICK` for `soft_shadows_aim()` in the
  library. That takes 2 to 15 ms on 4 cores for models with up to 170,000 triangles: they are looked at from 32 directions, the
  grid is coarser, and how much light surfaces give each other is a guess, the same everywhere on the model. When the model stops
  in the window the fine ones take over. If quick ones take longer than 33 ms too it has none there until it stops
- Textures that end at their edges or get mirrored there instead of repeating, and pixel art whose texels stay squares up
  close, with smooth edges between them: the samplers of glTF files (`wrapS`, `wrapT`, and `magFilter` `NEAREST`) and
  `-clamp on` in MTL files. In the library every texture of a `material_t` has its `texture_sampler_t`
- The window opens other models and panoramas: drop their files onto it or press `Ctrl+O`. `F5` reads the model again after
  you have changed it, and the camera and the animation stay where they are. The window's title says which model it is, and
  why a file can't be opened

### Changed

- `render_settings_t::culling` with `CULLING_AUTO`, `CULLING_OFF` and `CULLING_ON` takes the place of `cull_backfaces`, and `c`
  in the viewer goes through the three
- The images of a model are decoded, converted and get their mip levels on all cores, and the conversions go through 8
  texels at a time: DamagedHelmet of the glTF sample models, with textures of 2048 × 2048, loads in 130 instead of
  330 ms on 4 cores, Sponza with its 69 images in 0.5 instead of 2 s
- The default number of threads counts only the CPU cores the program may use: those `taskset` or `docker --cpuset-cpus`
  leave it, and no more than the time a control group gives it (`docker --cpus`, `CPUQuota=` of systemd; versions 1 and
  2). It used to start a thread for every core of the machine. With time for 2 of 4 CPUs the picture stood still for
  about 50 ms ten times a second; now the slowest frame of the 100k triangle knot takes 11 ms
- Texels, shadow maps and environments are looked up with single loads instead of AVX2's gather instructions, which take
  about 3 times as long on Intel CPUs with the fix for Downfall. On a Cascade Lake Xeon frames with textures, shadows or
  pbr shading take 6 to 22 % less time, and the pictures stay the same to the bit
- Textures are looked up with less work where 8 pixels next to each other need the same mip level and none of them is at an
  edge of the texture, which is the case nearly everywhere: frames with textures, normal maps or cutouts take 8 to 20 %
  less time on an Emerald Rapids Xeon, with the same pictures to the bit
- The program only draws the shadow map again when the light has moved. The sun of the sky stays where it is while the camera
  goes around the model, so its shadows don't cost anything but looking them up. For the torus full of holes that was a third
  of every frame
- Where several surfaces lie behind each other as the light sees them, their triangles get drawn into the shadow map from near to
  far, and what is hidden by then is left out. The shadow map of the Sponza building takes 5 instead of 8.5 ms on 4 cores of a
  Cascade Lake Xeon, that of the torus full of holes a tenth less
- With several threads each one keeps drawing the same part of the picture from frame to frame, as long as the parts take
  equally long, so most of the memory it writes to is still in its cache. Before, a tile went to whichever thread was free,
  and the threads spent much of their time waiting for memory out of each other's caches. On 4 cores of an Emerald Rapids
  Xeon a frame of the torus takes 0.53 instead of 1.19 ms, the 100k triangle knot 2.1 instead of 3.1 ms, models with
  physically based shading 20 to 35 % less time. On an older Xeon with half as much cache per core, frames take 10 to 37 %
  less. The pictures stay the same to the bit
- Every pixel gets its color only once, however many surfaces lie behind each other there: where that is the case OpenRast
  first finds out which triangle can be seen at every pixel, and then shades only those. A frame inside of the Sponza
  building of the glTF sample models takes 22 instead of 50 ms with physically based shading and 4 instead of 11 ms with
  smooth shading on 4 cores of an Emerald Rapids Xeon, other models with many layers take 5 to 35 % less time. The pictures
  stay the same to the bit without MSAA. With it a few pixels at outlines change with physically based shading, nearly all by
  1 of 255: the color a triangle gives a pixel doesn't depend on what is in front of it any more
- One thread does that too now. It guesses from up to 256 triangles of a mesh whether sorting all of them into tiles first takes
  less time than drawing them right away. Inside of the Sponza building frames take 59 to 65 % less time on one thread, those of
  models with parts behind each other 9 to 23 % less, and one with a single layer takes as long as before. The pictures stay the
  same to the bit
- Big triangles are drawn faster: blocks of 8 × 8 pixels next to them are skipped at once, also without MSAA, and tiles of the
  screen they don't reach never hear of them. Frames of a box or a room take 5 to 19 % less time, with the same pictures to
  the bit
- Models with many small triangles are drawn faster: vertices are transformed 8 at a time, and which side of a triangle is seen
  and which pixels it can cover is found out for 8 of them at once. Frames of the triangle knots with 100k and 400k triangles
  take 14 to 29 % less time, inside and above the Sponza building it is 11 to 19 % with 4 threads. The pictures stay the same to
  the bit
- Pixels get written 8 at once, those that don't change with what they had, instead of with AVX2's masked stores, which
  take 12 cycles on AMD's Zen 3 and Zen 4. On an EPYC with Zen 4 frames take 3 to 18 % less time, on Intel nothing changes
- All of that together makes OpenRast faster than Mesa's llvmpipe in every one of 34 measured configurations, by 1.6× to 8.8×
  on 4 cores of a cloud VM. With 0.1.0 it was 1.0× to 6.2×, on another such VM:
  [bench/RESULTS.md](https://github.com/Dogwalker-kryt/OpenRast/blob/main/bench/RESULTS.md)
- Models load about twice as fast with less than half the memory: the 400k triangle knot in 150 instead of 280 ms,
  and the program peaks at 100 instead of 230 MB. The OBJ parser is 4 to 5 times as fast: it reads the file in blocks,
  numbers such as `-12.375` or `1.5e-05` without `strtof()` (to exactly the float it gives), and puts the corners of
  all faces into one block, `obj_model.corners`, instead of one allocation each. `mesh_build()` finds the neighbours
  of all triangles once instead of searching for them twice per edge, and adds up a smooth normal once per position
  instead of once per corner; the meshes it builds are the same to the bit

### Fixed

- Errors and warnings went to stdout, so `openrast ... > log.txt` ended without a word about why there is no picture. They
  go to stderr now
- Nothing compiled with musl, the C library of Alpine Linux and others
- A second `openrast` next to one that was running ended at once, and the first one got a second window with its own model in it
- `-ppm` said it wrote the file when it couldn't (a full disk, for example); it now reports the error, and writes a
  row at a time instead of a byte at a time
- Small folds in models that bring their own normals showed as dark dots: a triangle there can face away from the
  normals around it and was turned against its neighbours, so it was lit from the wrong side. Neighbours with matching
  normals now stay wound alike, and such a mesh counts as closed again, which makes its shadow map faster
- Single pixels in the wrong color at the outlines of closed models, where the back of the model won against its front
- With MSAA, very bright things glowed too much from up to 7 pixels at the right end of a row in a tile
- Stripes and dots of shadow where a round surface turns away from the light, above all with normal maps
- Whether a picture was the same down to the last bit with any number of threads depended on how the compiler joined
  multiplications and additions, which it can do differently in every copy of a loop. The library is built with
  `-ffp-contract=off` now
- `-floor` hid parts of models that bring a floor of their own: both lay at the same height. It is a hair lower now
- A mesh drawn with a matrix that mirrors was lit from the wrong side, and with `-cull` its fronts were missing instead of
  its backs
- `image_load()` left its file open when memory ran out while reading it
- Running out of memory (a huge `-w` and `-h`, a huge model) ends with a message instead of a crash, also when it
  happens on one of the worker threads
- OBJ and MTL numbers are read with a `.` as the decimal point in any locale. A program that loaded a model after GTK
  or Qt switched to a German locale, for example, got "malformed obj line" for any model with decimals in it and lost
  its material colors; the parsers now switch their own thread to the C locale while they run

## 0.1.0 - 2026-12-18

The first release.

**Download** `openrast-0.1.0-linux-x86_64.zip` below, unpack it and run `./openrast -gtk -obj models/knot_100k.obj`.
It needs an x86-64 CPU with AVX2 and FMA (most from Intel since 2013 and from AMD since 2015), glibc 2.38 or newer and
GTK 4: Ubuntu 24.04 or newer, Debian 13, Fedora 39 or newer, Arch. `README.txt` in the zip has the controls; on
anything older, build from source with `make`.

### What OpenRast does

- Watertight edge-function rasterization, 8 pixels at a time with AVX2 and FMA: vertices snapped to 1/16 pixel, exact
  edge functions and the top-left fill rule, so neighbouring triangles never leave a gap or draw a pixel twice
- 4× MSAA, perspective-correct interpolation, clipping against the near plane and a guard band, a depth buffer
- Flat, smooth (per-pixel Blinn-Phong) and normals shading, up to 4 colored directional lights, shadow maps with
  percentage-closer filtering
- Wavefront OBJ and MTL with textures (mipmaps; nearest, bilinear or trilinear filtering) and normal or bump maps
- PNG, JPEG (baseline and progressive), TGA and PNM decoders written from scratch
- Multithreaded tile rendering whose image is the same bit for bit as with one thread
- A GTK 4 viewer, a benchmark mode and PPM output
- A library with one header, `openrast.hpp`, and everything in namespace `openrast`: CMake (`add_subdirectory()`,
  `FetchContent`, `find_package()`) or pkg-config
- Faster than Mesa's llvmpipe in 33 of 34 measured configurations, up to 7.9×:
  [bench/RESULTS.md](https://github.com/Dogwalker-kryt/OpenRast/blob/main/bench/RESULTS.md)

Until December 2026 the project was called DwRast.
