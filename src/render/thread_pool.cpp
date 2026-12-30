/**
 * @file
 * @brief worker threads that spin for a moment between jobs before they sleep
 */

#include "thread_pool.hpp"
#include "cpus.hpp"
#include <immintrin.h>
#include <utility>

namespace openrast {

namespace {

// about 50 to 100 microseconds of spinning on current cpus before a thread gives up and sleeps
constexpr int SPIN_ITERATIONS = 1 << 12;

} // namespace

unsigned thread_pool_t::hardware_threads() {
    return count_cpus(allowed_cpus()).threads;
}

unsigned thread_pool_t::physical_cores() {
    return count_cpus(allowed_cpus()).cores;
}

thread_pool_t::thread_pool_t(const unsigned thread_count) {
    const unsigned wanted = thread_count == 0 ? physical_cores() : thread_count;
    workers_.reserve(wanted - 1);
    try {
        for (unsigned i = 1; i < wanted; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
    } catch (const std::exception &) {
        // no more threads, a limit of the user or the container for example: those that run do all the work
    }
    thread_count_ = static_cast<unsigned>(workers_.size()) + 1;
    shares_ = std::make_unique<share_t[]>(thread_count_);
}

thread_pool_t::~thread_pool_t() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    for (std::thread &worker : workers_) worker.join();
}

void thread_pool_t::call_job(const unsigned thread) noexcept {
    try {
        job_fn_(job_context_, thread);
    } catch (...) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!error_) error_ = std::current_exception();
    }
}

void thread_pool_t::run_erased(const job_fn_t fn, void *context) {
    job_fn_ = fn;
    job_context_ = context;
    pending_.store(thread_count_ - 1, std::memory_order_relaxed);
    {
        // under the lock, so a worker about to sleep either sees the new generation or gets the notify
        std::lock_guard<std::mutex> lock(mutex_);
        generation_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();

    call_job(0);

    const auto all_done = [this] { return pending_.load(std::memory_order_acquire) == 0; };
    for (int i = 0; i < SPIN_ITERATIONS && !all_done(); ++i) _mm_pause();
    if (!all_done()) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, all_done);
    }
    // the workers wrote it before the last of them counted pending_ down
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

void thread_pool_t::worker_loop(const unsigned index) {
    uint64_t seen = 0;

    for (;;) {
        uint64_t current = generation_.load(std::memory_order_acquire);
        for (int i = 0; i < SPIN_ITERATIONS && current == seen; ++i) {
            _mm_pause();
            current = generation_.load(std::memory_order_acquire);
        }

        if (current == seen) {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stopping_ || generation_.load(std::memory_order_acquire) != seen; });
            if (stopping_) return;
            current = generation_.load(std::memory_order_acquire);
        }

        seen = current;
        call_job(index);

        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // the lock makes sure the caller is either still spinning or already waiting on done_
            std::lock_guard<std::mutex> lock(mutex_);
            done_.notify_one();
        }
    }
}

} // namespace openrast
