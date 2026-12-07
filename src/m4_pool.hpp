#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace qwen4m4 {

// Asymmetric work-stealing thread pool designed for Apple Silicon M4 (4 P-cores + 6 E-cores).
// Threads pull dynamic cache-friendly tiles from an atomic cursor so P-cores absorb more work
// and finish synchronously with E-cores without barrier tail-stalls.
class M4ThreadPool {
public:
    explicit M4ThreadPool(int n_threads = 8);
    ~M4ThreadPool();

    M4ThreadPool(const M4ThreadPool&) = delete;
    M4ThreadPool& operator=(const M4ThreadPool&) = delete;

    int num_threads() const { return n_threads_; }

    void parallel_for(int64_t total, int64_t min_tile, const std::function<void(int, int64_t, int64_t)>& fn);
    void parallel_threads(const std::function<void(int, int)>& fn);

private:
    void worker_loop(int tid);

    int n_threads_;
    std::vector<std::thread> workers_;

    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> active_workers_{0};
    std::atomic<int> n_sleeping_{0};
    std::atomic<bool> stop_{false};

    std::atomic<int64_t> cursor_{0};
    int64_t task_total_{0};
    int64_t task_tile_{1};
    bool is_per_thread_{false};
    const std::function<void(int, int64_t, int64_t)>* range_fn_{nullptr};
    const std::function<void(int, int)>* thread_fn_{nullptr};

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
};

// Non-blocking background I/O prefetcher (issues MADV_WILLNEED for upcoming MoE experts and cold PLE rows).
class AsyncExpertPrefetcher {
public:
    explicit AsyncExpertPrefetcher(int n_threads = 0);
    ~AsyncExpertPrefetcher();

    void start(int n_threads);
    void stop();
    bool enabled() const { return !workers_.empty(); }

    void prefetch_ranges(const void* const* addrs, const size_t* lens, int count);

private:
    struct Job {
        uintptr_t addr;
        size_t len;
    };

    void run();

    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<Job> queue_;
    size_t head_ = 0;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

} // namespace qwen4m4
