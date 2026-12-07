#pragma once
/** @file @brief A finite host job queue; workers never own query/cache/GPU state. */
#include <cstddef>
#include <functional>

namespace db {
/** @brief Run each index at most once, stop taking jobs after failure, always join active workers. */
void runModuleJobs(size_t count, size_t slots, const std::function<void(size_t)>& action);
}
