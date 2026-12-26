cmake_minimum_required(VERSION 3.20)

project(openrast
    VERSION 0.1.0
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
include(GNUInstallDirs)

# the interactive window. without GTK4 everything else still builds: rendering to PPM, the benchmark, the tests
option(OPENRAST_GTK "Build the interactive GTK4 window (-gtk)" ON)
if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    # used as a part of another project, the window only matters for the openrast program
    set(OPENRAST_GTK OFF)
endif()
if(OPENRAST_GTK)
    find_package(PkgConfig)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(GTK4 IMPORTED_TARGET gtk4>=4.6)
    endif()
    if(NOT GTK4_FOUND)
        message(WARNING "GTK 4.6 or newer not found, building without the window (-gtk). Install libgtk-4-dev for it, "
                        "or pass -DOPENRAST_GTK=OFF to silence this.")
        set(OPENRAST_GTK OFF)
    endif()
endif()

# OpenRast used from another project (add_subdirectory, FetchContent) builds only the library by default
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(OPENRAST_TOP_LEVEL ON)
else()
    set(OPENRAST_TOP_LEVEL OFF)
endif()
option(OPENRAST_BUILD_APP "Build the openrast program" ${OPENRAST_TOP_LEVEL})
option(OPENRAST_BUILD_TESTS "Build the unit tests (openrast_tests)" ${OPENRAST_TOP_LEVEL})
option(OPENRAST_BUILD_EXAMPLES "Build the examples in examples/" ${OPENRAST_TOP_LEVEL})
option(OPENRAST_INSTALL "Add the install rules (cmake --install)" ${OPENRAST_TOP_LEVEL})
set(OPENRAST_ARCH "native" CACHE STRING
    "-march= for OpenRast: native for the cpu it is built on, x86-64-v3 for any cpu with AVX2 and FMA")
set(OPENRAST_OPTIMIZATION "-O3" CACHE STRING
    "How much the compiler optimizes OpenRast, whatever the build type. make asan uses -O1, which compiles much faster")

# OpenRast is written for AVX2 and FMA: without them the compiler would fail on every intrinsic, so say it once here
include(CheckCXXSourceCompiles)
string(MAKE_C_IDENTIFIER "OPENRAST_ARCH_HAS_AVX2_FMA_${OPENRAST_ARCH}" OPENRAST_ARCH_CHECK)
set(CMAKE_REQUIRED_FLAGS "-march=${OPENRAST_ARCH}")
check_cxx_source_compiles("
#if !defined(__AVX2__) || !defined(__FMA__)
#error no AVX2 or FMA
#endif
int main() { return 0; }
" ${OPENRAST_ARCH_CHECK})
unset(CMAKE_REQUIRED_FLAGS)
if(NOT ${OPENRAST_ARCH_CHECK})
    message(FATAL_ERROR "OpenRast needs AVX2 and FMA, which -march=${OPENRAST_ARCH} doesn't turn on. With native, "
        "this CPU doesn't have them: -DOPENRAST_ARCH=x86-64-v3 builds for CPUs that do")
endif()

# the library: everything except the window
set(OPENRAST_CORE_SOURCES
    src/rasterizer/vector/vec.c
    src/obj_parser/obj_parser.c
    src/render/mesh.cpp
    src/render/animation.cpp
    src/render/lighting.cpp
    src/render/normal_map.cpp
    src/render/renderer.cpp
    src/render/renderer_textured.cpp
    src/render/renderer_textured_shadows.cpp
    src/render/renderer_pbr.cpp
    src/render/renderer_blended.cpp
    src/render/renderer_blended_pbr.cpp
    src/render/blended.cpp
    src/render/visible_first.cpp
    src/render/tile_shares.cpp
    src/render/pbr.cpp
    src/render/background.cpp
    src/render/glow.cpp
    src/render/shadow_filter.cpp
    src/render/shadow_map.cpp
    src/render/soft_bounces.cpp
    src/render/soft_directions.cpp
    src/render/soft_ground.cpp
    src/render/soft_shadows.cpp
    src/render/environment.cpp
    src/render/panorama.cpp
    src/render/sky.cpp
    src/render/thread_pool.cpp
    src/render/cpus.cpp
    src/render/material.cpp
    src/render/surface_map.cpp
    src/render/texture.cpp
    src/image/inflate.cpp
    src/image/huffman.cpp
    src/image/deflate.cpp
    src/image/png.cpp
    src/image/alpha.cpp
    src/image/image_file.cpp
    src/image/jpeg.cpp
    src/image/webp.cpp
    src/image/webp_lossy.cpp
    src/image/webp_lossy_write.cpp
    src/image/webp_lossless.cpp
    src/image/webp_lossless_write.cpp
    src/image/webp_write.cpp
    src/image/image.cpp
    src/image/hdr.cpp
    src/gltf/json.cpp
    src/gltf/gltf_reader.cpp
    src/gltf/gltf_animation.cpp
    src/gltf/gltf.cpp
)

# a compiler may turn a * b + c * d into one of two fused multiply-adds, which round differently, and it can pick another one in
# every copy it makes of a function: for one thread and for several of them, for example. pictures are the same for any number
# of threads, so there are only those that the code asks for
set(OPENRAST_SAME_BITS -ffp-contract=off)

set(OPENRAST_COMPILE_OPTIONS
    -Wall
    -Wextra
    -Wpedantic
    ${OPENRAST_OPTIMIZATION}
    -march=${OPENRAST_ARCH}
    ${OPENRAST_SAME_BITS}
)

# OPENRAST_VERSION_STRING and friends for code that uses the library
configure_file(cmake/openrast_version.h.in ${PROJECT_BINARY_DIR}/generated/openrast_version.h @ONLY)

add_library(openrast_core ${OPENRAST_CORE_SOURCES})
add_library(openrast::core ALIAS openrast_core)
set_target_properties(openrast_core PROPERTIES OUTPUT_NAME openrast EXPORT_NAME core)
target_include_directories(openrast_core
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
        $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/openrast>
)
target_compile_features(openrast_core PUBLIC cxx_std_17)
# the headers use AVX2 and FMA intrinsics, so everything that includes them needs these too
target_compile_options(openrast_core PRIVATE ${OPENRAST_COMPILE_OPTIONS} PUBLIC -mavx2 -mfma)
target_link_libraries(openrast_core PUBLIC Threads::Threads)

if(OPENRAST_BUILD_APP)
    # compiled for any x86-64 CPU and without the AVX2 flags of openrast_core, so it can say that the CPU lacks them
    add_library(openrast_cpu_check OBJECT src/cpu_check.cpp)
    target_compile_options(openrast_cpu_check PRIVATE -Wall -Wextra -Wpedantic -O2 -march=x86-64 -mtune=generic)

    add_executable(openrast src/main.cpp $<TARGET_OBJECTS:openrast_cpu_check>)
    target_compile_definitions(openrast PRIVATE OPENRAST_VERSION="${PROJECT_VERSION}")
    target_compile_options(openrast PRIVATE ${OPENRAST_COMPILE_OPTIONS})
    target_link_libraries(openrast PRIVATE openrast::core)

    if(OPENRAST_GTK)
        target_sources(openrast PRIVATE src/gtkui/ui.cpp)
        target_compile_definitions(openrast PRIVATE OPENRAST_HAVE_GTK=1)
        target_link_libraries(openrast PRIVATE PkgConfig::GTK4)
    endif()
endif()

if(OPENRAST_BUILD_TESTS)
    enable_testing()

    add_executable(openrast_tests
        tests/test_main.cpp
        tests/test_image.cpp
        tests/test_webp.cpp
        tests/test_texture.cpp
        tests/test_samplers.cpp
        tests/test_lighting.cpp
        tests/test_shadow_filter.cpp
        tests/test_normal_map.cpp
        tests/test_obj.cpp
        tests/test_gltf.cpp
        tests/test_animation.cpp
        tests/test_environment.cpp
        tests/test_pbr.cpp
        tests/test_background.cpp
        tests/test_glow.cpp
        tests/test_culling.cpp
        tests/test_soft_shadows.cpp
        tests/test_sky.cpp
        tests/test_materials.cpp
        tests/test_thread_pool.cpp
        tests/test_eights.cpp
        tests/test_visible_first.cpp
        tests/test_blended.cpp
        tests/test_unlit.cpp
        tests/test_tile_shares.cpp
        tests/test_application.cpp
    )
    target_compile_options(openrast_tests PRIVATE ${OPENRAST_COMPILE_OPTIONS})
    target_link_libraries(openrast_tests PRIVATE openrast::core)
    target_compile_definitions(openrast_tests PRIVATE OPENRAST_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")

    add_test(NAME openrast_tests COMMAND openrast_tests)
endif()

if(OPENRAST_BUILD_EXAMPLES)
    add_executable(render_obj examples/render_obj.cpp)
    target_compile_options(render_obj PRIVATE ${OPENRAST_COMPILE_OPTIONS})
    target_link_libraries(render_obj PRIVATE openrast::core)
endif()

# cmake --install: the library, its headers, a CMake package for find_package(openrast) and a pkg-config file
if(OPENRAST_INSTALL)
    include(CMakePackageConfigHelpers)
    set(OPENRAST_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/openrast)

    install(TARGETS openrast_core EXPORT openrastTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(DIRECTORY src/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/openrast
        FILES_MATCHING
            PATTERN "*.h"
            PATTERN "*.hpp"
            PATTERN "gtkui" EXCLUDE
            PATTERN "application.hpp" EXCLUDE
            PATTERN "log.h" EXCLUDE
            PATTERN "renderer_detail.hpp" EXCLUDE
            PATTERN "soft_shadows_detail.hpp" EXCLUDE
            PATTERN "tile_shares.hpp" EXCLUDE
            PATTERN "triangles8.hpp" EXCLUDE
            PATTERN "vectors8.hpp" EXCLUDE
            PATTERN "visible_first.hpp" EXCLUDE
            PATTERN "layers.hpp" EXCLUDE
            PATTERN "blended.hpp" EXCLUDE
            PATTERN "background.hpp" EXCLUDE
            PATTERN "c_numbers.hpp" EXCLUDE
    )
    install(FILES ${PROJECT_BINARY_DIR}/generated/openrast_version.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/openrast)
    install(EXPORT openrastTargets NAMESPACE openrast:: DESTINATION ${OPENRAST_CMAKE_DIR})

    configure_package_config_file(cmake/openrastConfig.cmake.in ${PROJECT_BINARY_DIR}/openrastConfig.cmake
        INSTALL_DESTINATION ${OPENRAST_CMAKE_DIR})
    # before 1.0 a new minor version may change the API
    write_basic_package_version_file(${PROJECT_BINARY_DIR}/openrastConfigVersion.cmake COMPATIBILITY SameMinorVersion)
    install(FILES ${PROJECT_BINARY_DIR}/openrastConfig.cmake ${PROJECT_BINARY_DIR}/openrastConfigVersion.cmake
        DESTINATION ${OPENRAST_CMAKE_DIR})

    # the prefix relative to the .pc file, so it still works after cmake --install --prefix somewhere else
    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(OPENRAST_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
    else()
        file(RELATIVE_PATH OPENRAST_PC_PREFIX "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/")
        string(REGEX REPLACE "/$" "" OPENRAST_PC_PREFIX "${OPENRAST_PC_PREFIX}")
        set(OPENRAST_PC_PREFIX "\${pcfiledir}/${OPENRAST_PC_PREFIX}")
    endif()
    configure_file(cmake/openrast.pc.in ${PROJECT_BINARY_DIR}/openrast.pc @ONLY)
    install(FILES ${PROJECT_BINARY_DIR}/openrast.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

    if(OPENRAST_BUILD_APP)
        install(TARGETS openrast RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
endif()

# libFuzzer targets for the file parsers and the renderer, clang only: make fuzz builds them into build-fuzz/
option(OPENRAST_FUZZERS "Build the libFuzzer targets in tests/fuzz (needs clang)" OFF)
if(OPENRAST_FUZZERS)
    set(OPENRAST_FUZZ_FLAGS -fsanitize=fuzzer,address,undefined,float-cast-overflow
                          -fno-sanitize-recover=undefined,float-cast-overflow -fno-omit-frame-pointer -g)
    # the library once more, with the coverage the fuzzers steer by
    add_library(openrast_fuzz_core STATIC ${OPENRAST_CORE_SOURCES})
    target_compile_options(openrast_fuzz_core PRIVATE ${OPENRAST_FUZZ_FLAGS} -O1 -march=${OPENRAST_ARCH} -mavx2 -mfma ${OPENRAST_SAME_BITS})
    foreach(target fuzz_image fuzz_model fuzz_gltf)
        add_executable(${target} tests/fuzz/${target}.cpp)
        target_compile_options(${target} PRIVATE ${OPENRAST_FUZZ_FLAGS} -O1 -march=${OPENRAST_ARCH} -mavx2 -mfma ${OPENRAST_SAME_BITS})
        target_link_options(${target} PRIVATE ${OPENRAST_FUZZ_FLAGS})
        target_link_libraries(${target} PRIVATE openrast_fuzz_core Threads::Threads)
    endforeach()
endif()

# bench/compare_llvmpipe renders the same frames with OpenRast and with Mesa's llvmpipe (OpenGL on the CPU):
# make compare checks that both draw the same image, then times both
option(OPENRAST_COMPARE "Build bench/compare_llvmpipe (needs the EGL and OpenGL headers, runs on Mesa's llvmpipe)" OFF)
if(OPENRAST_COMPARE)
    find_package(OpenGL REQUIRED COMPONENTS OpenGL EGL)
    add_executable(compare_llvmpipe bench/compare_llvmpipe.cpp)
    target_compile_options(compare_llvmpipe PRIVATE ${OPENRAST_COMPILE_OPTIONS})
    target_compile_definitions(compare_llvmpipe PRIVATE OPENRAST_HAVE_GTK=0)
    target_link_libraries(compare_llvmpipe PRIVATE openrast::core OpenGL::OpenGL OpenGL::EGL)
endif()
