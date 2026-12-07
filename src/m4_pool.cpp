#include "m4_pool.hpp"

#include <algorithm>
#include <cstdlib>
#include <sys/mman.h>
#include <unistd.h>

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace qwen4m4 {

namespace {

inline void cpu_pause() {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

inline bool pop_adaptive_tile(std::atomic<int64_t>& cursor,
                              int64_t total,
                              int64_t min_tile,
                              int64_t& out_start,
                              int64_t& out_end) {
    for (;;) {
        int64_t cur = cursor.load(std::memory_order_relaxed);
        if (cur >= total) return false;
        const int64_t rem = total - cur;
        int64_t max_tile = std::max<int64_t>(min_tile, std::min<int64_t>(1024, total / 32));
        int64_t tile = std::max(min_tile, rem / 16);
        tile = std::min(tile, max_tile);
        // Keep tile size a multiple of min_tile when > min_tile so 4-row / 8-row vector alignment holds
        if (tile > min_tile && min_tile >= 4) {
            tile = (tile / min_tile) * min_tile;
        }
        if (cur + tile > total) tile = total - cur;
        if (cursor.compare_exchange_weak(cur, cur + tile, std::memory_order_relaxed)) {
            out_start = cur;
            out_end   = cur + tile;
            return true;
        }
    }
}

} // namespace

M4ThreadPool::M4ThreadPool(int n_threads) {
    n_threads_ = std::max(1, n_threads);
#ifdef __APPLE__
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    workers_.reserve(n_threads_ > 1 ? static_cast<size_t>(n_threads_ - 1) : 0);
    for (int tid = 1; tid < n_threads_; ++tid) {
        workers_.emplace_back(&M4ThreadPool::worker_loop, this, tid);
    }
    while (n_sleeping_.load(std::memory_order_acquire) < (n_threads_ - 1)) {
        cpu_pause();
    }
}

M4ThreadPool::~M4ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(sleep_mtx_);
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    sleep_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void M4ThreadPool::worker_loop(int tid) {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    uint64_t seen_epoch = 0;

    for (;;) {
        uint64_t cur_epoch = epoch_.load(std::memory_order_acquire);
        if (cur_epoch == seen_epoch) {
            for (int spin = 0; spin < 8000; ++spin) {
                cur_epoch = epoch_.load(std::memory_order_acquire);
                if (cur_epoch != seen_epoch || stop_.load(std::memory_order_acquire)) break;
                cpu_pause();
            }
            if (cur_epoch == seen_epoch && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lock(sleep_mtx_);
                n_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                if (!stop_.load(std::memory_order_seq_cst) &&
                    epoch_.load(std::memory_order_seq_cst) == seen_epoch) {
                    sleep_cv_.wait(lock, [&] {
                        return stop_.load(std::memory_order_acquire) ||
                               epoch_.load(std::memory_order_acquire) != seen_epoch;
                    });
                }
                n_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                cur_epoch = epoch_.load(std::memory_order_acquire);
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen_epoch = cur_epoch;

        if (is_per_thread_) {
            (*thread_fn_)(tid, n_threads_);
        } else {
            int64_t s = 0, e = 0;
            while (pop_adaptive_tile(cursor_, task_total_, task_tile_, s, e)) {
                (*range_fn_)(tid, s, e);
            }
        }
        active_workers_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void M4ThreadPool::parallel_for(int64_t total, int64_t min_tile,
                                const std::function<void(int, int64_t, int64_t)>& fn) {
    if (total <= 0) return;
    if (n_threads_ == 1 || total <= min_tile) {
        fn(0, 0, total);
        return;
    }

    task_total_    = total;
    task_tile_     = std::max<int64_t>(1, min_tile);
    is_per_thread_ = false;
    range_fn_      = &fn;
    cursor_.store(0, std::memory_order_relaxed);
    active_workers_.store(n_threads_ - 1, std::memory_order_release);

    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (n_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lock(sleep_mtx_);
        sleep_cv_.notify_all();
    }

    int64_t s = 0, e = 0;
    while (pop_adaptive_tile(cursor_, total, task_tile_, s, e)) {
        fn(0, s, e);
    }

    while (active_workers_.load(std::memory_order_acquire) != 0) {
        cpu_pause();
    }
}

void M4ThreadPool::parallel_threads(const std::function<void(int, int)>& fn) {
    if (n_threads_ == 1) {
        fn(0, 1);
        return;
    }

    is_per_thread_ = true;
    thread_fn_     = &fn;
    active_workers_.store(n_threads_ - 1, std::memory_order_release);

    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (n_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lock(sleep_mtx_);
        sleep_cv_.notify_all();
    }

    fn(0, n_threads_);

    while (active_workers_.load(std::memory_order_acquire) != 0) {
        cpu_pause();
    }
}

AsyncExpertPrefetcher::AsyncExpertPrefetcher(int n_threads) {
    start(n_threads);
}

AsyncExpertPrefetcher::~AsyncExpertPrefetcher() {
    stop();
}

void AsyncExpertPrefetcher::start(int n_threads) {
    stop();
    if (n_threads <= 0) return;
    stop_ = false;
    for (int i = 0; i < n_threads; ++i) {
        workers_.emplace_back(&AsyncExpertPrefetcher::run, this);
    }
}

void AsyncExpertPrefetcher::stop() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    queue_.clear();
    head_ = 0;
}

void AsyncExpertPrefetcher::prefetch_ranges(const void* const* addrs, const size_t* lens, int count) {
    if (workers_.empty() || count <= 0) return;
    std::unique_lock<std::mutex> lock(mtx_, std::try_to_lock);
    if (!lock.owns_lock()) return; // never block compute thread
    const size_t pending = queue_.size() - head_;
    if (pending > 512) {
        // Trim stale front entries instead of discarding the latest layer's requests.
        head_ = queue_.size() - 128;
    }
    if (head_ > 256 && head_ >= queue_.size() / 2) {
        queue_.erase(queue_.begin(), queue_.begin() + static_cast<ptrdiff_t>(head_));
        head_ = 0;
    }
    for (int i = 0; i < count; ++i) {
        queue_.push_back({reinterpret_cast<uintptr_t>(addrs[i]), lens[i]});
    }
    cv_.notify_all();
}

void AsyncExpertPrefetcher::run() {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    for (;;) {
        Job j{};
        {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_.wait(lock, [&] { return stop_ || head_ < queue_.size(); });
            if (stop_) return;
            j = queue_[head_++];
            if (head_ == queue_.size()) {
                queue_.clear();
                head_ = 0;
            }
        }
        const uintptr_t p0 = j.addr & ~(page - 1);
        const uintptr_t p1 = (j.addr + j.len + page - 1) & ~(page - 1);
        madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
    }
}

} // namespace qwen4m4
