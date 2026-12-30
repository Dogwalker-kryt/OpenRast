#pragma once

/**
 * @file
 * @brief reading numbers with a '.' as the decimal point whatever locale the program uses
 */

#include <locale.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif

namespace openrast {

/**
 * @brief this thread reads numbers with the "C" locale while it exists, the rest of the program keeps its own:
 *        strtof() and strtod() read "1.5" as 1 where the decimal point is a comma, e.g. once a gtk or qt app switched
 *        to a german locale
 */
class c_numbers_t {
public:
    c_numbers_t() : c_(newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0))), previous_(c_ ? uselocale(c_) : static_cast<locale_t>(0)) {}
    ~c_numbers_t() {
        if (c_) {
            uselocale(previous_);
            freelocale(c_);
        }
    }
    c_numbers_t(const c_numbers_t &) = delete;
    c_numbers_t &operator=(const c_numbers_t &) = delete;

private:
    locale_t c_;
    locale_t previous_;
};

} // namespace openrast
