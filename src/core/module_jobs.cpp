#include "core/module_jobs.h"
#include "core/jit_jobs.h"
#include <atomic>
#include <exception>
#include <mutex>
#include <limits>
#include <vector>

namespace db {
void runModuleJobs(size_t count, size_t slots, const std::function<void(size_t)>& action) {
    checkedJitJobs(slots);
    if (count > std::numeric_limits<size_t>::max() - slots)
        throw std::overflow_error("module job count overflow");
    if (!count) return;
    if (!action) throw std::invalid_argument("missing module build action");
    std::atomic<size_t> next{0};
    std::atomic<bool> stopped{false};
    std::mutex mutex;
    std::exception_ptr failure;
    const auto work = [&] {
        while (!stopped.load()) {
            const auto index = next.fetch_add(1);
            if (index >= count) return;
            try { action(index); }
            catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (!failure) failure = std::current_exception();
                stopped.store(true);
            }
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(std::min(count, slots));
    try {
        for (size_t i = 0; i < std::min(count, slots); ++i) workers.emplace_back(work);
    } catch (...) {
        stopped.store(true);
        for (auto& worker : workers) worker.join();
        throw;
    }
    for (auto& worker : workers) worker.join();
    if (failure) std::rethrow_exception(failure);
}
}
