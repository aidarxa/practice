#pragma once
/** @file @brief Только отдельная диагностика отказа, не performance-измеритель. */
#include "core/execution.h"
#include <cstdlib>
#include <iostream>

namespace db::repair::memory {
using ScratchOwners = std::unordered_map<std::string, std::unique_ptr<DynamicDeviceBuffer<std::uint8_t>>>;

inline void traceFailure(const std::string& buffer, std::uint64_t bytes,
                         const DeviceRuntime& runtime, const ScratchOwners& owners) noexcept {
    if (!std::getenv("CRYSTAL_REPAIR_MEMORY_TRACE")) return;
    try {
        std::cerr << "[M1_FAILURE] buffer=" << buffer << " requested_bytes=" << bytes
                  << " resident_device_bytes=" << runtime.residentDeviceBytes()
                  << " resident_pinned_bytes=" << runtime.residentPinnedBytes() << '\n';
        for (const auto& owner : owners)
            if (owner.second)
                std::cerr << "[M1_OWNER] buffer=" << owner.first
                          << " capacity_bytes=" << owner.second->capacity() << '\n';
    } catch (...) {
        // Диагностика не должна подменять первоначальную ошибку выделения.
    }
}
} // namespace db::repair::memory
