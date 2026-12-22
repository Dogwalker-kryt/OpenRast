#pragma once

/**
 * @file
 * @brief persistent worker threads that run one job at a time on all threads
 */

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace openrast {

/**
 * @brief fixed set of worker threads that run one job at a time on all threads together
 * @note workers spin for a moment after a job before they go to sleep, a frame starts
 *       several jobs right after each other and waking a sleeping thread costs tens of microseconds
 */
class thread_pool_t {
public:
    /**
     * @param thread_count threads including the one calling run(), 0 = one per physical core this process may use
     * @note where the system doesn't let the program start that many, the pool gets by with fewer: size() says how many
     */
    explicit thread_pool_t(unsigned thread_count);
    ~thread_pool_t();

    thread_pool_t(const thread_pool_t &) = delete;
    thread_pool_t &operator=(const thread_pool_t &) = delete;

    unsigned size() const { return thread_count_; }

    /**
     * @brief calls job(thread_index) once on every thread, the caller is thread 0. returns when all calls returned
     * @note not reentrant, job must not call run() itself. when calls throw, the first exception is thrown again here,
     *       after all of them ended
     */
    template <typename Job>
    void run(Job &&job) {
        if (thread_count_ == 1) {
            job(0u);
            return;
        }
        using job_type = std::remove_reference_t<Job>;
        run_erased([](void *context, const unsigned thread) { (*static_cast<job_type *>(context))(thread); }, &job);
    }

    /**
     * @brief calls body(item, thread_index) for every item in [0, count), threads take the next free item
     *        when they are done with one, so items may take very different time. a single item runs on the
     *        calling thread (thread_index 0) without waking the others
     * @note after an exception the items nobody took yet are left out, run() throws it again
     */
    template <typename Body>
    void parallel_for(const size_t count, Body &&body) {
        if (count == 0) return;
        if (count == 1) {
            // waking the workers would take longer than most single items
            body(size_t{0}, 0u);
            return;
        }
        std::atomic<size_t> next{0};
        run([&](const unsigned thread) {
            try {
                for (size_t item = next.fetch_add(1, std::memory_order_relaxed); item < count;
                     item = next.fetch_add(1, std::memory_order_relaxed)) {
                    body(item, thread);
                }
            } catch (...) {
                next.store(count, std::memory_order_relaxed);
                throw;
            }
        });
    }

    /**
     * @return number of hardware threads this process may use, at least 1. less than the machine has with taskset or in a
     *         container with a limit
     */
    static unsigned hardware_threads();

    /**
     * @return cpu cores this process may use, at least 1: hardware_threads() without counting SMT siblings twice
     * @note the second thread of a core barely helps rasterizing, it makes small frames slower because
     *       every phase waits for the slowest thread
     */
    static unsigned physical_cores();

private:
    using job_fn_t = void (*)(void *, unsigned);

    void run_erased(job_fn_t fn, void *context);
    void call_job(unsigned thread) noexcept;
    void worker_loop(unsigned index);

    unsigned thread_count_ = 1;
    std::vector<std::thread> workers_;

    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;

    // a new job bumps the generation, every worker runs each generation once
    std::atomic<uint64_t> generation_{0};
    std::atomic<unsigned> pending_{0};
    bool stopping_ = false;

    job_fn_t job_fn_ = nullptr;
    void *job_context_ = nullptr;
    std::exception_ptr error_; // the first one a job threw
};

/**
 * @brief calls body(item) for every item in [0, count) on threads started just for this. for a few items that take
 *        milliseconds each, the images of a model for example: a pool that is there already starts them much faster
 * @param threads at most, 0 = one per physical core. there are never more than items
 * @note an exception of a body is thrown again here, like thread_pool_t::parallel_for() does
 */
template <typename Body>
void parallel_for(const size_t count, const unsigned threads, Body &&body) {
    if (count <= 1 || threads == 1) {
        for (size_t item = 0; item < count; ++item) body(item);
        return;
    }
    const size_t most = threads == 0 ? thread_pool_t::physical_cores() : threads;
    thread_pool_t pool(static_cast<unsigned>(std::min(count, most)));
    pool.parallel_for(count, [&body](const size_t item, unsigned) { body(item); });
}

} // namespace openrast
