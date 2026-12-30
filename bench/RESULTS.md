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

- cpu: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores
- frames: 100 per camera turn, reps: 3
- llvmpipe: llvmpipe (LLVM 20.1.2, 256 bits), OpenGL 4.5 (Core Profile) Mesa 25.2.8-0ubuntu0.24.04.5

### Default view (the model covers about 11 to 15 % of the image), smooth shading

| Model | Triangles | Size | 1 thread | | 4 threads | |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| torus | 2,304 | 1000 × 500 | 1.4 / 2.3 | **1.7×** | 1.0 / 1.3 | **1.3×** |
| torus | 2,304 | 1920 × 1080 | 4.2 / 6.8 | **1.6×** | 2.1 / 3.5 | **1.7×** |
| torus | 2,304 | 3840 × 2160 | 17.9 / 28.8 | **1.6×** | 8.4 / 11.4 | **1.4×** |
| textured torus | 4,096 | 1000 × 500 | 3.7 / 5.1 | **1.4×** | 1.6 / 2.0 | **1.3×** |
| textured torus | 4,096 | 1920 × 1080 | 11.3 / 14.2 | **1.3×** | 3.8 / 5.8 | **1.5×** |
| textured torus | 4,096 | 3840 × 2160 | 39.3 / 52.0 | **1.3×** | 13.8 / 18.7 | **1.4×** |
| knot 100k | 102,400 | 1000 × 500 | 7.5 / 24.6 | **3.3×** | 3.6 / 18.9 | **5.3×** |
| knot 100k | 102,400 | 1920 × 1080 | 13.7 / 41.1 | **3.0×** | 5.4 / 26.4 | **4.9×** |
| knot 100k | 102,400 | 3840 × 2160 | 33.9 / 76.3 | **2.3×** | 13.9 / 40.1 | **2.9×** |
| knot 400k | 409,600 | 1000 × 500 | 24.0 / 89.5 | **3.7×** | 8.1 / 49.7 | **6.2×** |
| knot 400k | 409,600 | 1920 × 1080 | 31.1 / 107.7 | **3.5×** | 12.6 / 46.9 | **3.7×** |
| knot 400k | 409,600 | 3840 × 2160 | 57.4 / 165.8 | **2.9×** | 22.8 / 57.5 | **2.5×** |

### Close-up (zoom 0.5, the model covers about 73 % of the image), smooth shading

| Model | Triangles | Size | 1 thread | | 4 threads | |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| torus | 2,304 | 1920 × 1080 | 13.4 / 16.3 | **1.2×** | 4.4 / 7.0 | **1.6×** |
| textured torus | 4,096 | 1920 × 1080 | 30.7 / 41.2 | **1.3×** | 9.5 / 13.1 | **1.4×** |
| textured torus | 4,096 | 3840 × 2160 | 132.9 / 135.0 | **1.0×** | 39.6 / 46.4 | **1.2×** |
| knot 100k | 102,400 | 1920 × 1080 | 24.9 / 54.5 | **2.2×** | 8.3 / 31.4 | **3.8×** |

### Normals shading (no lighting, the cheapest pixel shader)

| Model | Triangles | Size | 1 thread | | 4 threads | |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| knot 100k | 102,400 | 1920 × 1080 | 9.9 / 35.8 | **3.6×** | 4.2 / 19.8 | **4.7×** |

Largest difference between the runs of one configuration: 1.57× (openrast, knot 100k, 1920 × 1080, 1 thread).

## A second machine

The 1080p rows on an AMD Ryzen AI 9 HX 370 laptop (12 cores: 4 fast Zen 5 and 8 slower Zen 5c, llvmpipe with
LLVM 20.1.2, 256 bits), median ms as above, best of 3 runs. The single thread runs are pinned to one fast core with
`taskset`, otherwise the result depends on the core they land on.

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

- **OpenRast is faster in 33 of the 34 configurations**, by 1.2× to 6.2×. In the last one, a textured close-up in
  4K on one thread, both are level (1.0×, within 2 %; in an earlier run llvmpipe was the 2 % ahead).
- **Many triangles: 2.2× to 6.2×.** llvmpipe runs its vertex stage (fetching, the vertex shader, clipping, triangle
  setup and binning) on the calling thread, only rasterizing and shading the pixels is spread over its render threads. With 4 threads the
  100k triangle knot at 1000 × 500 only goes from 24.6 to 18.9 ms on llvmpipe, but from 7.5 to 3.6 ms on OpenRast,
  which transforms and bins on all threads.
- **Few triangles, many pixels: 1.2× to 1.7×.** Here both spend their time in the same per-pixel work and
  llvmpipe's JIT compiled shaders are good at it.
- **Textures are the closest: 1.0× to 1.5×.** llvmpipe's texture sampler is fast, and trilinear sampling is the most
  expensive part of OpenRast's pixel work. That is the place to look for OpenRast's next speedup.
- **Threads**: OpenRast gets 2× to 3.4× faster with 4 threads, the most where there are many pixels to shade
  (textured close-up in 4K: 132.9 → 39.6 ms). Only the smallest job, the plain torus at 1000 × 500 that takes about
  a millisecond, gains just 1.4×.

Keep in mind:

- The main tables are from one machine, a virtual one with 4 cores, and its timings are noisy: the runs of one configuration were
  up to 1.57× apart, which is why the tables show the best of three.
- llvmpipe is a complete, conformant OpenGL implementation and pays for being general. OpenRast does exactly this one
  job: one mesh, one light, one shading model. The OpenGL calls themselves cost next to nothing here, a frame is
  one or two draw calls.
- Both are compiled for the machine they run on: OpenRast with `-march=native`, llvmpipe JIT-compiles for the CPU it
  finds (here 256 bit AVX2).

## Run it yourself

```sh
sudo apt install libegl-dev libgl-dev libopengl-dev libegl-mesa0 libgl1-mesa-dri
make compare            # about half an hour on 4 cores, results in build-compare/results.md
make compare QUICK=1    # only the 1080p rows, once
```

Single runs:

```sh
build-compare/compare_llvmpipe bench llvmpipe models/knot_400k.obj 1920 1080 -threads 1
build-compare/compare_llvmpipe check models/textured_torus.obj 1920 1080 -zoom 0.5 -ppm /tmp/torus-
```
