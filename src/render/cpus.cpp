/**
 * @file
 * @brief counts the cpus this process may use from what linux says in /sys and /proc
 */

#include "cpus.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <fstream>
#include <set>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

namespace openrast {

namespace {

/**
 * @return the first two numbers of a file, 0 for those it doesn't have
 */
std::array<long long, 2> read_numbers(const std::string &path) {
    std::array<long long, 2> numbers{};
    if (FILE *file = fopen(path.c_str(), "r")) {
        if (fscanf(file, "%lld %lld", &numbers[0], &numbers[1]) < 1) numbers = {};
        fclose(file);
    }
    return numbers;
}

/**
 * @return for how many cpus the control groups this process is in give it time, rounded down. the biggest number without a limit
 */
unsigned limit_of_groups(const std::string &root) {
    long long limit = UINT_MAX;
    std::ifstream groups(root + "/proc/self/cgroup");
    for (std::string line; std::getline(groups, line);) {
        // a line for every hierarchy, number:controllers:path. version 2 has a single one, without controllers
        const size_t controllers = line.find(':') + 1;
        const size_t path_start = line.find(':', controllers) + 1;
        const std::string names = "," + line.substr(controllers, path_start - controllers - 1) + ",";
        const bool version_2 = names == ",,";
        if (!version_2 && names.find(",cpu,") == std::string::npos) continue;

        // a group can't have more than the ones around it. in a container the path can be the one outside of it: what isn't
        // there has no numbers
        const std::string directory = root + (version_2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/cpu");
        std::string path = line.substr(path_start);
        for (;;) {
            // how many microseconds it may use, of how many. "max" and -1 are no limit
            const std::string group = directory + path;
            const std::array<long long, 2> time =
                version_2 ? read_numbers(group + "/cpu.max")
                          : std::array<long long, 2>{read_numbers(group + "/cpu.cfs_quota_us")[0], read_numbers(group + "/cpu.cfs_period_us")[0]};
            if (time[0] > 0 && time[1] > 0) limit = std::min(limit, time[0] / time[1]);
            const size_t slash = path.rfind('/');
            if (slash == std::string::npos) break;
            path.erase(slash);
        }
    }
    return static_cast<unsigned>(limit);
}

} // namespace

std::vector<unsigned> allowed_cpus() {
    std::vector<unsigned> cpus;
#ifdef __linux__
    // the kernel wants room for every cpu it could have, which can be more than fit into one cpu_set_t
    for (size_t count = 1; count <= 64; count *= 2) {
        std::vector<cpu_set_t> sets(count);
        const size_t bytes = count * sizeof(cpu_set_t);
        if (sched_getaffinity(0, bytes, sets.data()) == 0) {
            for (unsigned cpu = 0; cpu < bytes * CHAR_BIT; ++cpu) {
                if (CPU_ISSET_S(cpu, bytes, sets.data())) cpus.push_back(cpu);
            }
            break;
        }
        if (errno != EINVAL) break;
    }
#endif
    if (cpus.empty()) {
        for (unsigned cpu = 0; cpu < std::max(1u, std::thread::hardware_concurrency()); ++cpu) cpus.push_back(cpu);
    }
    return cpus;
}

cpu_count_t count_cpus(const std::vector<unsigned> &cpus, const std::string &root) {
    // every cpu lists those of its core: count the different lists. one that doesn't tell counts as a core of its own
    std::set<std::string> cores;
    for (const unsigned cpu : cpus) {
        const std::string name = "cpu" + std::to_string(cpu);
        std::ifstream file(root + "/sys/devices/system/cpu/" + name + "/topology/thread_siblings_list");
        std::string siblings;
        cores.insert(std::getline(file, siblings) ? siblings : name);
    }
    const auto count = [limit = limit_of_groups(root)](const size_t n) { return std::max(1u, static_cast<unsigned>(std::min<size_t>(n, limit))); };
    return {count(cpus.size()), count(cores.size())};
}

} // namespace openrast
