# OpenRast vs. Mesa llvmpipe

How fast is OpenRast compared with an established CPU rasterizer? The opponent is
[llvmpipe](https://docs.mesa3d.org/drivers/llvmpipe.html), the software OpenGL driver of Mesa: it JIT-compiles
every shader and the fixed-function stages with LLVM into SIMD code, renders tiles on all cores and is what Linux
falls back to without a GPU. It is not a toy, which makes it a good yardstick.

## Method

`bench/compare_llvmpipe.cpp` loads a model once with OpenRast's own loader and then either renders it with OpenRast or
uploads the very same data to OpenGL 3.3 (core profile, EGL without a window) and renders it with llvmpipe:

- **Same input**: vertices, normals, colors and texture coordinates of OpenRast's render mesh, the same model, view and
  projection matrices and the same light. Textures get OpenRast's own mip levels, so both filter the same texels.
- **Same work**: per-pixel Blinn-Phong with the same formula (`ambient + diffuse · n·l`, specular `(n·h)^32`),
  two-sided lighting, trilinear filtering, no back-face culling, depth test, no MSAA.
- **Same buffers**: 8 bit RGBA color and a 32 bit float depth buffer, cleared every frame.
- **Same loop**: 5 warmup frames, then the camera does one full turn around the model in 100 frames, like
  `-bench`. A frame is the time from clearing until the image is done (`glFinish()` for llvmpipe). Reading the image
  back from OpenGL is not counted, although OpenRast's image already is in memory the caller can read.
- **Same threads**: with 1 thread llvmpipe runs with `LP_NUM_THREADS=0`, which does everything on the calling thread
  like OpenRast. With 4 threads both use 4 render threads; llvmpipe's vertex stage stays on the calling thread, that is
  how it works.
- **Same image**: before timing, `compare_llvmpipe check` renders one frame with both and compares them. Over the
  pixels either of them drew, the colors differ by 0.05 to 0.3 of 255 on average and fewer than 0.05 % of the pixels
  are more than 16 apart or drawn by only one of them: rounding, edge pixels and, with textures, slightly different
  mip levels. A lighting error of 1 % of full brightness already fails the check. CI runs it on every push.

Flat shading is left out: it needs per-triangle data that a plain OpenGL draw call does not have, so llvmpipe would
have to do extra work OpenRast doesn't.

Every configuration ran 3 times, alternating which renderer went first; the tables show the best median.

## Results

Median frame time in ms, OpenRast / llvmpipe; the factor is how many times faster OpenRast is.

- cpu: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores
- frames: 100 per camera turn, reps: 3
- OpenRast: December 2026, commit b15cd11
- llvmpipe: llvmpipe (LLVM 20.1.2, 256 bits), OpenGL 4.5 (Core Profile) Mesa 25.2.8-0ubuntu0.24.04.5

### Default view (the model covers about 11 to 15 % of the image), smooth shading

| Model | Triangles | Size | 1 thread | | 4 threads | |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| torus | 2,304 | 1000 × 500 | 1.1 / 1.9 | **1.8×** | 0.3 / 0.8 | **2.8×** |
| torus | 2,304 | 1920 × 1080 | 3.1 / 5.2 | **1.6×** | 0.8 / 2.2 | **2.7×** |
| torus | 2,304 | 3840 × 2160 | 12.9 / 29.9 | **2.3×** | 2.6 / 8.6 | **3.3×** |
| textured torus | 4,096 | 1000 × 500 | 2.2 / 3.9 | **1.8×** | 0.6 / 1.5 | **2.5×** |
| textured torus | 4,096 | 1920 × 1080 | 6.4 / 11.9 | **1.9×** | 1.7 / 4.0 | **2.4×** |
| textured torus | 4,096 | 3840 × 2160 | 25.1 / 46.8 | **1.9×** | 5.1 / 11.6 | **2.3×** |
| knot 100k | 102,400 | 1000 × 500 | 5.8 / 18.5 | **3.2×** | 1.8 / 12.7 | **6.9×** |
| knot 100k | 102,400 | 1920 × 1080 | 10.1 / 32.6 | **3.2×** | 3.2 / 16.3 | **5.0×** |
| knot 100k | 102,400 | 3840 × 2160 | 28.0 / 64.7 | **2.3×** | 6.6 / 26.4 | **4.0×** |
| knot 400k | 409,600 | 1000 × 500 | 12.8 / 57.2 | **4.5×** | 3.9 / 34.7 | **8.8×** |
| knot 400k | 409,600 | 1920 × 1080 | 25.1 / 81.9 | **3.3×** | 7.2 / 35.7 | **5.0×** |
| knot 400k | 409,600 | 3840 × 2160 | 46.5 / 129.9 | **2.8×** | 12.6 / 41.2 | **3.3×** |

### Close-up (zoom 0.5, the model covers about 73 % of the image), smooth shading

| Model | Triangles | Size | 1 thread | | 4 threads | |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| torus | 2,304 | 1920 × 1080 | 7.6 / 13.7 | **1.8×** | 2.0 / 4.6 | **2.3×** |
| textured torus | 4,096 | 1920 × 1080 | 19.4 / 33.1 | **1.7×** | 4.2 / 9.2 | **2.2×** |
| textured torus | 4,096 | 3840 × 2160 | 69.3 / 116.0 | **1.7×** | 17.5 / 33.7 | **1.9×** |
| knot 100k | 102,400 | 1920 × 1080 | 20.0 / 41.9 | **2.1×** | 4.9 / 19.5 | **4.0×** |

### Normals shading (no lighting, the cheapest pixel shader)

| Model | Triangles | Size | 1 thread | | 4 threads | |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| knot 100k | 102,400 | 1920 × 1080 | 7.4 / 28.8 | **3.9×** | 2.3 / 14.0 | **6.2×** |

Largest difference between the runs of one configuration: 1.40× (openrast, torus, 1920 × 1080, 4 threads).

## A second machine

The 1080p rows on an AMD Ryzen AI 9 HX 370 laptop (12 cores: 4 fast Zen 5 and 8 slower Zen 5c, llvmpipe with
LLVM 20.1.2, 256 bits), median ms as above, best of 3 runs. They were measured with an earlier version, OpenRast has become
faster since then. The single thread runs are pinned to one fast core with `taskset`, otherwise the result depends on the core
they land on.

| Model | View | 1 thread | | 12 threads | |
| --- | --- | ---: | ---: | ---: | ---: |
| torus | default | 2.1 / 4.3 | **2.0×** | 0.6 / 1.2 | **2.1×** |
| textured torus | default | 6.9 / 9.7 | **1.4×** | 1.2 / 2.3 | **1.9×** |
| knot 100k | default | 6.3 / 20.8 | **3.3×** | 1.4 / 10.7 | **7.9×** |
| knot 400k | default | 15.8 / 53.8 | **3.4×** | 3.4 / 26.1 | **7.7×** |
| torus | close-up | 6.7 / 9.9 | **1.5×** | 1.2 / 2.2 | **1.8×** |
| textured torus | close-up | 20.0 / 25.8 | **1.3×** | 3.0 / 4.1 | **1.4×** |
| knot 100k | close-up | 10.9 / 29.7 | **2.7×** | 1.8 / 11.8 | **6.5×** |
| knot 100k | normals shading | 5.5 / 17.9 | **3.3×** | 1.1 / 9.2 | **8.2×** |

OpenRast is ahead in every row. With many triangles the lead grows with the number of threads, because llvmpipe's vertex
stage stays on one of them. Textures are again the closest.

## What the numbers say

- **OpenRast is faster in all 34 configurations**, by 1.6× to 8.8×.
- **Many triangles: 2.1× to 8.8×.** llvmpipe runs its vertex stage (fetching, the vertex shader, clipping, triangle
  setup and binning) on the calling thread, only rasterizing and shading the pixels is spread over its render threads. With 4 threads the
  100k triangle knot at 1000 × 500 only goes from 18.5 to 12.7 ms on llvmpipe, but from 5.8 to 1.8 ms on OpenRast,
  which transforms and bins on all threads.
- **Few triangles, many pixels: 1.6× to 3.3×.** Here both spend their time in the same per-pixel work and
  llvmpipe's JIT compiled shaders are good at it. On one thread the two are closest, 1.6× to 2.3×, with and without a texture.
- **Threads**: OpenRast gets 3.1× to 5.0× faster with 4 threads, llvmpipe 1.5× to 4.0×. Every thread of OpenRast clears
  its tiles right before it draws into them, and gets the same ones in the next frame. The larger the picture the more that
  helps.

Keep in mind:

- The main tables are from one machine, a virtual one with 4 cores, and its timings are noisy: the runs of one configuration were
  up to 1.40× apart, which is why the tables show the best of three.
- llvmpipe is a complete, conformant OpenGL implementation and pays for being general. OpenRast does exactly this one
  job: one mesh, one light, one shading model. The OpenGL calls themselves cost next to nothing here, a frame is
  one or two draw calls.
- Both are compiled for the machine they run on: OpenRast with `-march=native`, llvmpipe JIT-compiles for the CPU it
  finds (here 256 bit AVX2).

## Run it yourself

```sh
sudo apt install libegl-dev libgl-dev libopengl-dev libegl-mesa0 libgl1-mesa-dri
make compare            # about 10 minutes on 4 cores, results in build-compare/results.md
make compare QUICK=1    # only the 1080p rows, once
```

Single runs:

```sh
build-compare/compare_llvmpipe bench llvmpipe models/knot_400k.obj 1920 1080 -threads 1
build-compare/compare_llvmpipe check models/textured_torus.obj 1920 1080 -zoom 0.5 -ppm /tmp/torus-
```
