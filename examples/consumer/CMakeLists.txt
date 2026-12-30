# A project of its own that uses an installed OpenRast:
#
#   cmake -S . -B build -DCMAKE_INSTALL_PREFIX=$HOME/.local && cmake --build build && cmake --install build
#   cmake -S examples/consumer -B build-consumer -DCMAKE_PREFIX_PATH=$HOME/.local && cmake --build build-consumer
#
# CI builds it this way to check that the installed package works.
cmake_minimum_required(VERSION 3.20)
project(openrast_consumer LANGUAGES CXX)

find_package(openrast 0.1 REQUIRED)

add_executable(render_obj ../render_obj.cpp)
target_link_libraries(render_obj PRIVATE openrast::core)
