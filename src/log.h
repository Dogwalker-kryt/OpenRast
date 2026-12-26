#pragma once

/**
 * @file
 * @brief colored log lines for the terminal: log_info(), log_warn(), log_error(), log_bench() and the others
 */

/**
 * Terminal output helpers, usable from C and C++.
 *
 * every line looks like:  [tag]   message
 * the ANSI_* macros are string literals so they can be glued into format strings:
 *     log_info("loaded " ANSI_BOLD "%s" ANSI_RESET, path);
 *
 * log_warn() and log_error() write to stderr, all the others to stdout. colors are stripped automatically where that is not a
 * terminal, or when NO_COLOR is set
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define ANSI_RESET   "\033[0m"
#define ANSI_BOLD    "\033[1m"
#define ANSI_DIM     "\033[2m"
#define ANSI_GRAY    "\033[90m"
#define ANSI_RED     "\033[31m"
#define ANSI_GREEN   "\033[32m"
#define ANSI_YELLOW  "\033[33m"
#define ANSI_BLUE    "\033[34m"
#define ANSI_MAGENTA "\033[35m"
#define ANSI_CYAN    "\033[36m"

#define LOG_LINE_MAX 1024

/**
 * @return whether a terminal shows what goes to stream, stdout or stderr
 */
static inline bool log_use_color(FILE *stream) {
    static int use_color[2] = {-1, -1};
    int *color = &use_color[stream == stderr];
    if (*color < 0) *color = isatty(stream == stderr ? STDERR_FILENO : STDOUT_FILENO) && getenv("NO_COLOR") == NULL;
    return *color != 0;
}

/**
 * @brief removes every "ESC [ ... m" sequence in place
 */
static inline void log_strip_ansi(char *text) {
    char *out = text;

    for (const char *in = text; *in; ++in) {
        if (in[0] == '\033' && in[1] == '[') {
            in += 2;
            while (*in && *in != 'm') ++in;
            if (!*in) break;
            continue;
        }
        *out++ = *in;
    }
    *out = '\0';
}

/**
 * @param stream stdout, or stderr for what went wrong: that has to be seen when the rest goes somewhere else
 * @param tag_color color of the [tag]
 * @param text_color color for the whole message, "" for the default terminal color
 */
static inline void log_vwrite(FILE *stream, const char *tag_color, const char *tag, const char *text_color, const char *fmt, va_list args) {
    char message[LOG_LINE_MAX];
    vsnprintf(message, sizeof(message), fmt, args);

    char line[LOG_LINE_MAX + 64];
    snprintf(line, sizeof(line), "%s%-8s" ANSI_RESET " %s%s" ANSI_RESET "\n", tag_color, tag, text_color, message);

    if (!log_use_color(stream)) log_strip_ansi(line);
    if (stream != stdout) fflush(stdout); // what was said before comes first, when both end up in the same place
    fputs(line, stream);
}

#define LOG_DEFINE(name, stream, tag_color, tag, text_color) \
    __attribute__((format(printf, 1, 2))) \
    static inline void name(const char *fmt, ...) { \
        va_list args; \
        va_start(args, fmt); \
        log_vwrite(stream, tag_color, tag, text_color, fmt, args); \
        va_end(args); \
    }

LOG_DEFINE(log_info,  stdout, ANSI_BOLD ANSI_BLUE,    "[info]",  "")
LOG_DEFINE(log_ok,    stdout, ANSI_BOLD ANSI_GREEN,   "[ok]",    "")
LOG_DEFINE(log_warn,  stderr, ANSI_BOLD ANSI_YELLOW,  "[warn]",  "")
LOG_DEFINE(log_error, stderr, ANSI_BOLD ANSI_RED,     "[error]", "")
LOG_DEFINE(log_bench, stdout, ANSI_BOLD ANSI_MAGENTA, "[bench]", "")
LOG_DEFINE(log_gtk,   stdout, ANSI_BOLD ANSI_CYAN,    "[gtk]",   "")
LOG_DEFINE(log_debug, stdout, ANSI_GRAY,              "[debug]", ANSI_GRAY)
LOG_DEFINE(log_exit,  stdout, ANSI_GRAY,              "[exit]",  ANSI_GRAY)

#undef LOG_DEFINE

/**
 * @brief prints the "OpenRast  version · cpu rasterizer" header
 */
static inline void log_header(const char *version) {
    char line[256];
    snprintf(line, sizeof(line), "\n  " ANSI_BOLD ANSI_MAGENTA "OpenRast" ANSI_RESET "  " ANSI_GRAY "v%s · cpu rasterizer" ANSI_RESET "\n\n", version);

    if (!log_use_color(stdout)) log_strip_ansi(line);
    fputs(line, stdout);
}
