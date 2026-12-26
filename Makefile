# Thin wrapper around CMake, so `make clean && make` just works.
# The real build config stays in CMakeLists.txt.
#
#   make                 configure (if needed) + build into build/
#   make clean           delete build/
#   make rebuild         clean + build
#   make gtk             real time preview of MODEL
#   make bench           headless benchmark of MODEL
#   make test            build and run the unit tests
#   make asan            address/UB sanitizer build into build-asan/
#   make fuzz            libFuzzer targets (clang) into build-fuzz/, then runs FUZZER for FUZZ_TIME seconds
#   make models          generate all test models into models/
#   make compare         OpenRast vs. Mesa llvmpipe (OpenGL on the CPU): image check, then frame times
#   make speed           this working tree vs. another version of OpenRast (BASE=commit): frame times and pictures
#   make docs            API reference with doxygen into build-docs/html/
#   make media           the README's animations, pictures and benchmark chart into docs/media/
#   make release         the Linux release zip into dist/ (a portable x86-64-v3 build)
#
# variables: MODEL=models/knot_400k.obj FRAMES=200 W=1920 H=1080 ARGS="..." FUZZER=image|model FUZZ_TIME=300

BUILD_DIR  ?= build
ASAN_DIR   ?= build-asan
FUZZ_DIR   ?= build-fuzz
COMPARE_DIR ?= build-compare
SPEED_DIR  := build-speed
DOCS_DIR   ?= build-docs
MODELS_DIR ?= models
GENERATOR  ?= $(if $(shell command -v ninja 2>/dev/null),Ninja,Unix Makefiles)

BIN        := $(BUILD_DIR)/openrast
GEN_MODELS := scripts/gen_test_models.py
ALL_MODELS := $(addprefix $(MODELS_DIR)/,torus.obj cube.obj knot_100k.obj knot_400k.obj textured_torus.obj checker_plane.obj bumpy_torus.obj lattice_torus.obj material_spheres.obj room.obj neon_knot.obj glass_balls.obj jellyfish.glb)

# the version in project() of CMakeLists.txt
VERSION   ?= $(shell sed -n 's/^ *VERSION \([0-9.]*\)$$/\1/p' CMakeLists.txt)

FUZZER    ?= image
FUZZ_TIME ?= 300

MODEL  ?= $(MODELS_DIR)/knot_100k.obj
FRAMES ?= 200
SIZE_ARGS = $(if $(W),-w $(W)) $(if $(H),-h $(H))

# float-cast-overflow is not part of gcc's undefined, nan or huge floats converted to integers are undefined too.
# -g1 has the line numbers the sanitizers' backtraces need, and no local variables: with -g, tracking them through
# the big pixel loops makes gcc take three times as long. -O1 (below) more than halves the rest of the time, and
# optimizes less of the undefined behavior away before the checks see it
ASAN_FLAGS := -fsanitize=address,undefined,float-cast-overflow -fno-omit-frame-pointer -g1

.PHONY: all build clean rebuild gtk bench test asan fuzz compare speed docs media release models help

all: build

$(BUILD_DIR)/CMakeCache.txt:
	cmake -S . -B $(BUILD_DIR) -G "$(GENERATOR)"

# cmake --build re-runs the configure step by itself when CMakeLists.txt changes
build: $(BUILD_DIR)/CMakeCache.txt
	cmake --build $(BUILD_DIR)

clean:
	rm -rf $(BUILD_DIR) $(ASAN_DIR) $(FUZZ_DIR) $(COMPARE_DIR) $(SPEED_DIR) $(DOCS_DIR) build-release dist

rebuild: clean
	$(MAKE) build

# no prerequisite on the script on purpose, so your own models in models/ never get overwritten
$(MODELS_DIR)/%.obj $(MODELS_DIR)/%.glb:
	python3 $(GEN_MODELS) $@

models: $(ALL_MODELS)

gtk: build $(MODEL)
	$(BIN) -gtk -model $(MODEL) -z $(SIZE_ARGS) $(ARGS)

bench: build $(MODEL)
	$(BIN) -model $(MODEL) -z -bench $(FRAMES) $(SIZE_ARGS) $(ARGS)

test: build
	$(BUILD_DIR)/openrast_tests $(ARGS)

# configures every time, so a build-asan/ from before gets the current flags too
asan:
	cmake -S . -B $(ASAN_DIR) -G "$(GENERATOR)" -DOPENRAST_OPTIMIZATION=-O1 \
		-DCMAKE_C_FLAGS="$(ASAN_FLAGS)" \
		-DCMAKE_CXX_FLAGS="$(ASAN_FLAGS)" \
		-DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
	cmake --build $(ASAN_DIR)

# the corpus grows in build-fuzz/corpus-FUZZER and is kept between runs, crashes land in build-fuzz/.
# configures every time, so a build-fuzz/ from before a renamed option still gets the fuzzers turned on
fuzz:
	CC=clang CXX=clang++ cmake -S . -B $(FUZZ_DIR) -G "$(GENERATOR)" -DOPENRAST_FUZZERS=ON -DOPENRAST_GTK=OFF
	cmake --build $(FUZZ_DIR) --target fuzz_$(FUZZER)
	python3 tests/fuzz/make_seeds.py $(FUZZ_DIR)/seeds
	mkdir -p $(FUZZ_DIR)/corpus-$(FUZZER)
	$(FUZZ_DIR)/fuzz_$(FUZZER) $(FUZZ_DIR)/corpus-$(FUZZER) $(FUZZ_DIR)/seeds/$(FUZZER) \
		-max_total_time=$(FUZZ_TIME) -rss_limit_mb=3000 -timeout=20 -artifact_prefix=$(FUZZ_DIR)/ \
		$(if $(wildcard tests/fuzz/$(FUZZER).dict),-dict=tests/fuzz/$(FUZZER).dict) $(ARGS)

# results in build-compare/results.txt (raw) and results.md, see bench/RESULTS.md. QUICK=1 runs a short subset
compare:
	cmake -S . -B $(COMPARE_DIR) -G "$(GENERATOR)" -DOPENRAST_COMPARE=ON -DOPENRAST_GTK=OFF
	cmake --build $(COMPARE_DIR) --target compare_llvmpipe
	BIN=$(COMPARE_DIR)/compare_llvmpipe MODELS=$(MODELS_DIR) OUT=$(COMPARE_DIR) bench/run_compare.sh

# without BASE it compares with the version where this branch left origin/main. ROUNDS=20 is slower and more exact
speed:
	python3 bench/speed.py $(BASE)

# warnings (comments that contradict the code) end up in build-docs/warnings.txt and fail the target
docs:
	mkdir -p $(DOCS_DIR)
	( cat docs/Doxyfile; echo "OUTPUT_DIRECTORY = $(DOCS_DIR)"; echo "WARN_LOGFILE = $(DOCS_DIR)/warnings.txt" ) | doxygen -
	@if [ -s $(DOCS_DIR)/warnings.txt ]; then cat $(DOCS_DIR)/warnings.txt; exit 1; fi
	@echo "open $(DOCS_DIR)/html/index.html"

# recording the viewer also needs xvfb, xdotool and openbox, it is skipped without them
media: build
	BIN=$(BIN) scripts/make_readme_media.sh
	python3 scripts/make_bench_chart.py docs/media

release:
	scripts/package_release.sh $(VERSION)

help:
	@sed -n '1,20p' Makefile | sed 's/^# \{0,1\}//'
