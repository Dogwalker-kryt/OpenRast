#pragma once

/**
 * @file
 * @brief __always_inline for C libraries that don't have it: glibc defines it in its own headers, musl (Alpine Linux) doesn't
 */

#include <stdint.h> // the one of glibc brings its __always_inline along

#ifndef __always_inline
#define __always_inline inline __attribute__((__always_inline__))
#endif
