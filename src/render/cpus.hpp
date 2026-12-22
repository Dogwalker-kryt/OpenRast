#pragma once

/**
 * @file
 * @brief how many cpus this process may use, which can be less than the machine has
 */

#include <string>
#include <vector>

namespace openrast {

struct cpu_count_t {
    unsigned threads; // cpus, at least 1
    unsigned cores;   // without counting the threads of a core twice, at least 1
};

/**
 * @return the numbers of the cpus the calling thread, and those it starts, may run on (taskset and docker --cpuset-cpus
 *         take some away). all of the machine where that can't be found out
 */
std::vector<unsigned> allowed_cpus();

/**
 * @brief counts cpus, but no more than the control groups of this process give it time for: with a limit of 2.5 cpus
 *        (docker --cpus=2.5, CPUQuota=250% of systemd) it is 2. more threads get more done, but they use up their time
 *        early and then stand still for the rest of every tenth of a second, which shows when they draw
 * @param cpus what allowed_cpus() gives
 * @param root comes before /proc and /sys, for tests
 */
cpu_count_t count_cpus(const std::vector<unsigned> &cpus, const std::string &root = "");

} // namespace openrast
