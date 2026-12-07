#pragma once
/** @file @brief Независимый учёт успешных публичных PCUDA allocation/free опыта.
 * Не читает DeviceRuntime counters и не видит скрытые аллокации драйвера/JIT.
 */
#include "core/size_expression.h"
#include <algorithm>
#include <map>
#include <stdexcept>

namespace db::repair::memory {
enum class AllocationKind { Device, Pinned };
struct AllocationTotals {
    std::uint64_t live = 0, peak = 0, allocations = 0, frees = 0;
};
class AllocationLedger {
public:
    void allocated(void* pointer, std::uint64_t bytes, AllocationKind kind) {
        if (!pointer || owners_.count(pointer)) throw std::runtime_error("Invalid/duplicate observed allocation");
        auto& value = mutableTotals(kind);
        const auto live = checkedSizeAdd(value.live, bytes);
        const auto allocations = checkedSizeAdd(value.allocations, 1);
        owners_.emplace(pointer, Owner{bytes, kind});
        value.live = live;
        value.peak = std::max(value.peak, live);
        value.allocations = allocations;
    }
    std::uint64_t freed(void* pointer, AllocationKind kind) {
        const auto owner = owners_.at(pointer);
        if (owner.kind != kind) throw std::runtime_error("Observed free uses the wrong memory kind");
        auto& value = mutableTotals(kind);
        const auto frees = checkedSizeAdd(value.frees, 1);
        value.live -= owner.bytes;
        value.frees = frees;
        owners_.erase(pointer);
        return owner.bytes;
    }
    const AllocationTotals& totals(AllocationKind kind) const {
        return kind == AllocationKind::Device ? device_ : pinned_;
    }
    std::size_t owners() const { return owners_.size(); }
private:
    struct Owner { std::uint64_t bytes; AllocationKind kind; };
    std::map<void*, Owner> owners_;
    AllocationTotals device_, pinned_;
    AllocationTotals& mutableTotals(AllocationKind kind) {
        return kind == AllocationKind::Device ? device_ : pinned_;
    }
};
} // namespace db::repair::memory
