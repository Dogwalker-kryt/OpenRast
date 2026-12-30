/**
 * @file
 * @brief the program stops with a message on a CPU without AVX2 or FMA, before anything else of it runs. without
 *        this it would crash with "Illegal instruction" at the first of them
 * @note this file is compiled for any x86-64 CPU (the openrast_cpu_check target in CMakeLists.txt) and must stay
 *       free of code that other files compile too, like inline functions and templates from C++ headers: the
 *       linker keeps one copy of those, which could be the AVX2 one of another file
 */

#include <stdio.h>
#include <stdlib.h>

namespace {

// priority 101 runs it before the constructors of the other files, which have the default priority, and main()
__attribute__((constructor(101))) void require_avx2_and_fma() {
    __builtin_cpu_init();
    // both also need the operating system to save the AVX registers, which __builtin_cpu_supports() checks too
    const bool avx2 = __builtin_cpu_supports("avx2");
    const bool fma = __builtin_cpu_supports("fma");
    if (avx2 && fma) return;

    const char *missing = !avx2 && !fma ? "AVX2 and FMA" : (!avx2 ? "AVX2" : "FMA");
    fprintf(stderr,
            "openrast: this CPU has no %s. OpenRast needs AVX2 and FMA, which most x86-64 CPUs from Intel since 2013 "
            "and from AMD since 2015 have\n",
            missing);
    exit(1);
}

} // namespace
