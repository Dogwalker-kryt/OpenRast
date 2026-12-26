# How OpenRast is tested

```sh
make test                          # all of it, every group in a process of its own, on all cores
make test ARGS="raster texture"    # only these groups
make asan                          # builds with AddressSanitizer and UBSan, then: build-asan/openrast_tests
make fuzz FUZZER=model             # random input, see below
make speed BASE=main               # faster or slower than another version? see below
```

The tests are in [tests/](../tests), one file per topic. There is no test framework: `CHECK()` in
`tests/test_common.hpp` counts, and says which line failed. Where it can be done, a result is compared with a formula, with a
simpler implementation that is easy to believe, or with the same picture made in another way. Reference pictures that
somebody once looked at and found right are not used.

GitHub Actions (`.github/workflows/ci.yml`) builds with GCC and Clang and runs the tests on every push, again under
AddressSanitizer and UBSan without GTK, and once more with musl and libc++ in place of glibc and libstdc++, which give the
random scenes of the tests other shapes too. It fuzzes the three targets for a minute each, builds the API reference, installs
the library and builds the example against it, and checks that OpenRast draws the same images as Mesa's llvmpipe (see
[bench/RESULTS.md](../bench/RESULTS.md)).

## Drawing

`test_main.cpp`, `test_eights.cpp`, `test_culling.cpp`, `test_visible_first.cpp`, `test_thread_pool.cpp`, `test_tile_shares.cpp`

- Randomly jittered triangle grids and fans around a shared vertex cover every pixel exactly once, on both the float and
  the double path, and every MSAA sample too.
- What is said about whole blocks of pixels, all inside of a triangle or all outside, is compared with every sample in them, in
  whole numbers. A triangle gets into the list of every tile it covers a sample of, and big ones not into those next to them.
- Tiles of every width from 1 to 40 pixels, with memory around them that crashes the test when anything touches it, get the
  same pixels whether 8 of them are written at once or only those a triangle covers.
- 8 vertices or triangles at once give the same as one after the other: places, normals and shadow coordinates to the bit, areas with
  the right sign down to triangles as thin as a hair, the same pixels, the same triangles in the same order and the same tiles. The
  camera is outside or in the middle of them, and some vertices aren't numbers or are infinitely far away.
- Interpolation is perspective-correct, and a floor reaching behind the camera is clipped correctly.
- Mesh building fixes mixed winding and keeps inside-out meshes inside out.
- Every thread count renders bit-for-bit the same color and depth as one thread, with and without MSAA, with textures,
  normal maps, shadows, soft shadows, backgrounds and glow.
- With MSAA a pixel whose center is covered gets exactly the color it gets without. One with only its outer samples covered
  never takes its color from outside the triangle, and the same one when some of them are hidden. The resolve mixes exactly
  k / 4 of a color, and a mesh drawn in two calls gives the same image as drawn in one.
- One renderer with several threads draws a long row of frames, with one or more meshes, with and without a clear, MSAA and
  shadow maps, in pictures of different sizes. Each looks to the bit as if a new renderer with one thread had drawn it.
- Every tile is drawn once and by the thread that has it, no share of the tiles could be fairer by a tile, and as long as all
  tiles take the same time as before no tile changes its thread.
- Finding out first what can be seen and then drawing only that gives the same colors and depths to the bit as a call for every
  single triangle, one after the other: for triangles all over the place, many of them exactly as far away as others, with
  holes, normal maps, shadows and MSAA, from outside, inside and in tiles of every shape. No pixel is nearer than the nearest
  corner of its triangle by more than the code reckons with, also in triangles as thin as a hair.
- The samples of a mesh stand for as many triangles as it has and for the same area, whatever sizes they are and however regular it
  is, and also when some of them are broken. What one thread guesses from them about its tiles is what is in the tiles when
  every triangle is a sample, and close to it when they stand for many. It takes tiles for several layers and none for a single one,
  and the picture is the same to the bit either way.
- Leaving out hidden back faces doesn't change what a picture shows: closed models cover the same pixels with and without
  them, from every side and with every shading, and the picture is the same to the bit from inside, where the near plane
  cuts a model open, and through the holes of cutouts. Models with closed and open parts only lose the backs of the closed
  ones, sheets back to back and parts turned inside out none.
- One-sided materials show the side the file calls the front, whatever their normals and neighbours say. A matrix that
  mirrors gives the picture of a mirrored model, with its normal maps and shadows.

## Textures

`test_texture.cpp`, `test_samplers.cpp`, `test_normal_map.cpp`, `test_materials.cpp`

- Per-pixel derivatives are compared with finite differences, mip levels with an exact area average, and every sampler
  with a reference implementation, for textures that repeat, end or get mirrored at their edges and for blocky ones.
- Those also have to look like textures with everything past the edges in their image, and like squares drawn with 64
  samples per pixel.
- Clipped triangles carry their texture coordinates like unclipped ones, and a texture shows up the right way round.
- Through the hole of a cutout in front of another surface shows exactly the pixels and depths of that surface alone, with
  every shading, filter and MSAA setting, though the cutout comes first. Its solid part looks exactly like a surface that
  isn't a cutout.
- The color of texels nobody can see makes no difference: pictures of a cutout and of smoke are the same to the bit whether it
  is black, white or random, and when all the others have one color, the same as if these had it too, near and far, with
  every shading, filter and MSAA setting. Texel by texel the colors are compared with the averages they stand for.
- With MSAA each pixel on the edge of a hole shows exactly the share of its samples that lie on either side, and the slopes
  the samplers give for that are checked for every filter. The shadow map of a cutout is empty in the hole, and a closed box
  with a cutout lid lets the light through onto the inside of its floor.

## Glass and smoke

`test_blended.cpp`

- The layers of random pixels are compared with lists kept on the side, also when there are more than fit, and what they
  are mixed to with the formula in double precision: as light, as colors and both in one pixel, with and without MSAA, with
  pixels behind them that say how bright they are. So are the average colors at the edge of a lamp, colors no light has, and
  lamps that can hardly be seen. What is behind something solid doesn't change a single bit.
- Random triangles that cut through each other, with every shading, textures, normal maps, shadows, glow and MSAA, look like a
  picture put together one by one: each triangle alone, drawn solid once for its color and once more for its alpha.
- That picture is the same to the bit with any number of threads, in one call or in several. It is the same in any order of
  the triangles, but for single pixels where two of them are exactly as far away.
- With an alpha of 1 it is the same to the bit as the picture of a solid material.
- Up to 300 panes behind each other look like the formula says, in light and in colors.
- Things that hide less than half of what is behind them don't change a shadow map or soft shadows, others cast the shadow
  a solid thing does.

## Unlit surfaces

`test_unlit.cpp`

- An image with every value in every channel fills the picture, with every shading, in bright light and with shadows on it:
  every pixel is its texel, to the bit.
- Random triangles with factors, vertex colors, textures, holes and layers are compared with rays followed one by one in
  double precision.
- Neither lamps, shadows, normal maps, the surroundings, the exposure nor the rest of a material change a bit of them, and
  the lit triangles of the same mesh are the same to the bit as without them. For the light around them they are like dull
  surfaces that don't glow (`test_soft_shadows.cpp`).

## Physically based shading

`test_pbr.cpp`, `test_environment.cpp`, `test_lighting.cpp`

- A second version of the shader, written from the formulas in double precision, gives the same colors for random
  materials, lights and views. The table of how much light rough surfaces mirror matches a sum over directions.
- White surfaces in white surroundings are invisible, however rough or metallic they are: they give back exactly the light
  they get.
- The pictures with one light each add up to the picture with all of them.
- Blurred environments are compared with the integrals they stand for, for every roughness, and what is on the right in an
  `.hdr` panorama is mirrored on the right.

## Shadows

`test_shadow_filter.cpp`, `test_lighting.cpp`

- How much light gets to a place is computed a second time, in double precision and texel by texel: for 74,000 places in random
  maps of 1 to 512 texels, with lights of all sizes, the library is less than 0.000002 off. The tables that only save work are
  compared with the map, and without them every bit stays the same.
- The light at a straight edge fades like that of a disc that a line cuts, over a width that grows with the distance of the edge
  and the size of the light. A bigger light makes a shadow softer, but as much light is missing in all of it as before, and no
  light gets through what is closed.
- Flat surfaces that the light only grazes, up to 89.9 degrees, and spheres and bowls don't shadow themselves, seen from
  either side.
- In pictures of a floor every pixel has the light that the second version gives the place it shows: with every shading, with
  textures, normal maps, glass and MSAA, from both sides, mirrored, and where the floor goes on behind the camera. So does the
  ground of a panorama.

## Soft shadows and bounced light

`test_soft_shadows.cpp`

- They are compared with formulas where there are some, and with rays followed one by one where there are none: the shadow
  of a sphere or a square on the ground, from a hair above it to high up, boxes that stand on the ground, hang over it or go
  through it, what a glowing square or a narrow lamp gives a floor and the ground, up close and far away (Lambert's formula),
  sunlight that a colored floor throws onto the plate above it, folds, plates with holes, the inside of things that are open,
  thin slabs with light on one side.
- The directions from which the scene is looked at stand for all of the light: whichever way a surface faces, they give it
  what the environment does. Each of them alone throws a shadow of the right size at the right place, whose edges are as soft
  as the light from around that direction makes them, and a second, simple version of the shadows on the ground, one number at
  a time, gets the same ones.
- The places where surfaces look up that light are found again by a second, simple version, one point after the other: for
  plates that lie anywhere, some of them mirrored, with every kind of side that is never drawn.
- In a closed room whose walls all glow, every place on them is as bright as a formula says, and looks like a room without
  walls in light of that brightness.
- The quick ones for models that move go through the same comparisons with rays and with the simple versions. Their guess of the
  bounced light is right in a closed room whose walls all look the same, and in other scenes about as much as the light that is
  followed, on surfaces and on the ground.
- Nothing changes where nothing is in the way. A floor looks the same whether it is a mesh of its own, a part of the model
  or the ground of a panorama. All of it comes out bit for bit the same with any number of threads, however the work is split
  up.

## Sky, backgrounds and glow

`test_sky.cpp`, `test_background.cpp`, `test_glow.cpp`

- Every pixel of a background shows the light from where it looks, computed in double precision: the panorama, the ground
  with a shadow worked out on paper, and the discs of the lights. Behind meshes it fills exactly the samples none of them
  covers.
- Where only some points of a block are computed, the picture is compared with one that has every pixel computed for itself:
  with skies, noise, single bright or dark pixels, random shadows on the ground, and lights smaller than a pixel. What
  changes slowly is at most 1 of 255 off. Elsewhere a pixel may show what can be seen up to an eighth of a pixel next to it.
- Shadows on a page that fade toward the borders of the picture have in every pixel the share of the ones that don't that the formula
  says, and nothing changes further inside, on a panorama or with other numbers of threads.
- A page of one color has exactly this color wherever nothing changes the light on it, for all 256 values of a channel, any
  exposure and any lights, as if the picture had been cleared with it. The shadows on it are those on the ground of a panorama that
  has the same light everywhere.
- A sun put into a panorama comes out of it again with the same light, direction and size.
- The sky is compared with light that was followed on 400,000 random paths per direction through the same air: it is
  within 1.5 to 4.5 % of that on average, with a high and with a low sun. Sky, sun and ground are one scene, a surface like
  the ground in their light looks like the ground in the picture.
- The glow of a single pixel has the shape of the bell curves it stands for, computed in double precision, in the middle of
  a picture and at its edges. Mirrored and turned pictures glow the same way, a lamp that covers a quarter of a pixel's
  samples gives a quarter of the light, and where nothing is too bright a picture stays the same to the bit, whatever
  colors it has.

## Files

`test_image.cpp`, `test_obj.cpp`, `test_gltf.cpp`

- The image decoders are tested on 147 generated files covering every PNG color type, bit depth, filter and compression
  mode, TGA and PNM variants, and 29 JPEGs (eight chroma subsamplings, progressive and custom scan scripts, restart
  intervals, 16 bit quantization tables, gray, RGB, CMYK and YCCK) that have to decode to exactly the pixels of
  libjpeg-turbo.
- 50 of them are WebP files that have to decode to exactly the pixels of libwebp. It wrote some of them itself: lossy ones of
  every quality, lossless ones, with palettes and with alpha. The others are put together bit by bit, to have what no encoder
  writes: lossy frames with every setting of the header and random bits after it, and lossless ones with all transforms in
  different orders, codes of up to 15 bits, several groups of them and copies from each of the 120 closest pixels.
- Truncated and randomly corrupted files fail cleanly. JPEGs and WebPs patched to use unsupported or invalid features (arithmetic
  coding, 12 bit, fractional subsampling, an over-subscribed Huffman table, a frame outside of the animation, ...) fail with the
  right reason.
- `scripts/gen_image_fixtures.py` generates the files again; the JPEG part compiles `scripts/jpeg_fixture_tool.c` and needs the
  libjpeg-turbo headers (`libjpeg-turbo8-dev`), the WebP part needs Pillow (`pip install pillow`).
- Deflate gives back data that takes every path of the compressor (long runs, matches at the far end of the window, stored
  block limits, blocks of different kinds after each other) and compresses it to about what zlib does. Encoded PNGs have
  well-formed chunks, decode to the same pixels and between them use all five row filters, with alpha and without.
- WebP files (`test_webp.cpp`) are read back by the decoder. Lossless ones have to be exactly the picture that went in, for about 320
  pictures with alpha and without: noise, few colors, slopes, things that are there several times, up to the largest sides. How
  big they get is compared with a list, so nothing that makes them small can break without a test that fails. The same goes for
  the size and the error of lossy ones with nine qualities. Alpha is off by no more than the quality allows, and what was invisible or
  solid still is. For each guess of the decoder there is an alpha that follows it except for some noise, which has to be gone.
  Colors that nobody can see don't change a byte of a file, and what is next to them looks about as good as without alpha. Gray
  noise shows that the encoder knows what the decoder will see, or its error would grow toward the end of the picture.
- Animated PNGs and WebPs are taken apart by a reader that is as strict as the specification: the order of the chunks, the numbers that count
  them, sizes and durations. Every frame has to look like the one that went in, for any number of them, and only the part that
  changed may be in the file. A disk that is full is an error, not a broken file.
- Pictures with alpha are put on random pages and compared with what should be there: edges that cover any part of a pixel, with
  gray shadows behind them on every page and colored ones on white, and a glow on black, at most 2 of 255 off each.
- The OBJ parser reads 50,000 numbers to exactly the float `strtof()` gives (random ones, what exporters write, and decimals
  right next to the halfway point between two floats), lines of every length across the blocks it reads, and the same
  numbers in a locale with a decimal comma.
- The glTF loader is tested on files the tests build in memory, as `.gltf` with data URIs and as `.glb`: every component type,
  interleaved, sparse and quantized accessors, node transforms that turn, scale and mirror, strips and fans, instancing,
  one- and two-sided materials, materials with embedded PNG textures for everything they can say, texture transforms, texture
  coordinate sets, samplers, normal maps and alpha modes, the scene to show, and about 45 broken files that each have to fail
  with the right reason, from a cut-off `.glb` to an index past the vertices. A cube read from glTF and from OBJ gives the
  same render mesh.
- Its JSON parser is tested on values, escapes, numbers beyond a double, nesting depth and the line and column of errors.

## Models that move

`test_animation.cpp`

- 400 random models, with trees of nodes that turn, stretch and mirror, skins with up to 16 bones per vertex, morph targets,
  instances and parts without normals, are written as `.glb` files and read back. At rest and in three random poses each, every
  corner of every triangle has to be where a second, simple implementation in double puts it, to a few parts in ten million,
  with its normal, its tangent, the normal of its face and the order of its corners. The same models read without the
  animation have to look the same as at rest. Back at rest the mesh has to have the same bits as before.
- Big models give the same bits on 1, 2, 3 and 5 threads as `mesh_pose()` on its own.
- Clips are sampled at 24,000 moments between their keys, on them, before the first and after the last, against the formulas of the
  glTF specification in double.
- A small flag with a skin, a morph target and a clip gets one thing after the other broken, 31 in all, from a bone that doesn't
  exist to keys that go back in time. Only what depends on it may stop moving, and there has to be a warning that says why.
- What a file hides by giving it no size stays finite and has no normals, tangents point somewhere at right angles to theirs even
  when a morph target turns those onto them, and mirrored twice is still mirrored once.
- Closed boxes that move may leave out their back faces and ones that bend may not, in poses that mirror them too.

`test_application.cpp`

- What the window and the benchmark keep from frame to frame: a model that moves has the soft shadows of its pose in every frame,
  the same to the bit as the ones the library computes for it. When it stops, fine ones take their place after a few frames. When
  the light changes again before they are done, those for the last light win. And when they take too long the window goes without
  them until the model stops, but never the benchmark.
- Files that are opened while it runs: the picture of a model is the same to the bit as if the program had been started with it,
  whatever was there before, one that can't be read changes no pixel, and the same model once more keeps the camera and the moment
  of its animation. A panorama is seen at once, and the next one takes its place.
- What is behind the model: the names of `-background`, and pictures with a transparent one. Put on a white, a blue and a black page
  they look like the ones the program draws for these pages, with MSAA, glass, shadows and glow, in every shading mode.
- Turntables have as many frames as their length and an animation ask for, and each one is the picture the program draws for that
  moment, whether or not anything else moves. The camera and the animation are where they were afterwards.

## Fuzzing

Three [libFuzzer](https://llvm.org/docs/LibFuzzer.html) targets in `tests/fuzz/` feed random input to everything that reads
files, with AddressSanitizer and UBSan:

- `image` runs the PNG, JPEG, WebP, TGA, PNM and `.hdr` decoders, builds mipmaps of what they decode and sends it through the PNG
  and WebP encoders and back, and checks that deflate gives back the input whatever it is.
- `model` parses an OBJ and an MTL file, builds the mesh and renders it with every shading mode, with and without culling and
  MSAA, from near and far, with every lighting preset, with shadow maps of odd sizes, with soft shadows and bounced light, in
  front of a panorama with and without a ground, with glow, with bump maps read as heights and as normals, with cutouts and
  with see-through materials.
- `gltf` reads a `.gltf` or `.glb` file, which the dictionary `tests/fuzz/gltf.dict` helps it put together, builds the mesh, puts it
  into a pose of its animations and renders it the same ways.

They need Clang and its runtime libraries (`clang` and `libclang-rt-18-dev` on Ubuntu 24.04):

```sh
make fuzz FUZZER=model FUZZ_TIME=600
```

The seeds come from the test data (`tests/fuzz/make_seeds.py`), what the fuzzer learns stays in `build-fuzz/corpus-<name>/` for
the next run, and inputs that crash are written to `build-fuzz/`. Fixed so far: a face index of `-9223372036854775808`
overflowed when it was negated, and coordinates or colors near the float limit made NaN colors that were converted to
integers.

## Speed

`make speed` answers whether a change makes OpenRast faster or slower, and whether it changes pictures nobody meant to
change. It builds the program twice, from the working tree and from the version `BASE` names (a commit, branch or tag, by
default the one where the branch left `origin/main`), and draws eleven scenes with both:

```sh
make speed                     # about four minutes
make speed BASE=HEAD ROUNDS=20 # what isn't committed yet, more exactly
```

Frame times differ by several percent from one minute to the next, more than most changes make. So both versions run
right after each other, ten times, and take turns in who goes first. The table shows the middle one of the ten ratios, and the
range the real one is in with at least 95 % probability. For the pictures it says whether they are the same to the bit, or how
many pixels differ and by how much.

GitHub Actions does the same for every push and pull request and puts the table into the summary of the run. It never fails
because something got slower: that is for people to weigh against what they got for it.
