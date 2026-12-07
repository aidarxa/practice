#pragma once
/** @file @brief Host resource limits for external module builds, not device JIT threads. */
#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>

namespace db {
/** @brief An unknown hardware count permits one slot, never an unbounded pool. */
inline size_t jitJobLimit(unsigned detected = std::thread::hardware_concurrency()) {
    return detected ? detected : 1;
}
inline size_t checkedJitJobs(size_t jobs, size_t limit = jitJobLimit()) {
    if (!jobs || jobs > limit)
        throw std::runtime_error("jit_jobs must be between 1 and " + std::to_string(limit) + " (logical CPU limit)");
    return jobs;
}
inline size_t defaultJitJobs() { return std::min<size_t>(4, jitJobLimit()); }
}
