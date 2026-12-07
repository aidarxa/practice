/** @file @brief Только диагностический executable: linker --wrap публичного PCUDA.
 * Ничего не подменяет в установленном runtime. Четыре публичных вызова пересылаются
 * без изменения, кроме явно выбранной однократной синтетической ошибки allocate.
 * Все записи/чтения sysfs внутри наблюдаемого процесса; не для сравнения времени.
 */
#include "allocation_ledger.h"
#include "../positive_uint.h"
#include <AdaptiveCpp/pcuda/pcuda_runtime.hpp>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string_view>

extern "C" {
pcudaError_t __real_pcudaAllocateDevice(void**, std::size_t);
pcudaError_t __real_pcudaAllocateHost(void**, std::size_t);
pcudaError_t __real_pcudaFree(void*);
pcudaError_t __real_pcudaFreeHost(void*);
}

namespace db::repair::memory {
namespace {
std::uint64_t failAttempt() {
    const auto* text = std::getenv("CRYSTAL_REPAIR_FAIL_DEVICE_ATTEMPT");
    if (!text) return 0;
    return positiveUnsigned(text, "Invalid diagnostic allocation attempt");
}
void writeVram(std::FILE* log) {
    const auto* path = std::getenv("CRYSTAL_REPAIR_VRAM_USED_PATH");
    unsigned long long bytes = 0;
    auto* input = path ? std::fopen(path, "r") : nullptr;
    const bool read = input && std::fscanf(input, "%llu", &bytes) == 1;
    if (input) std::fclose(input);
    if (read) std::fprintf(log, ",\"global_vram_used_bytes\":%llu", bytes);
    else std::fputs(",\"global_vram_used_bytes\":null", log);
}
class Observer {
public:
    Observer() : fail_(failAttempt()) {
        const auto* path = std::getenv("CRYSTAL_REPAIR_ALLOCATION_LOG");
        if (!path) throw std::runtime_error("Diagnostic executable requires CRYSTAL_REPAIR_ALLOCATION_LOG");
        log_ = std::fopen(path, "wx");
        if (!log_) throw std::runtime_error("Cannot create new diagnostic allocation log");
    }
    ~Observer() {
        write("final", AllocationKind::Device, nullptr, 0, pcudaSuccess, false);
        std::fclose(log_);
    }
    pcudaError_t allocate(void** pointer, std::size_t bytes, AllocationKind kind) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (kind == AllocationKind::Device) device_attempt_ = checkedSizeAdd(device_attempt_, 1);
        const bool injected = kind == AllocationKind::Device && device_attempt_ == fail_;
        const auto status = injected ? pcudaErrorMemoryAllocation :
            (kind == AllocationKind::Device ? __real_pcudaAllocateDevice(pointer, bytes) :
                                             __real_pcudaAllocateHost(pointer, bytes));
        if (status == pcudaSuccess) ledger_.allocated(*pointer, bytes, kind);
        write("allocate", kind, status == pcudaSuccess ? *pointer : nullptr, bytes, status, injected);
        return status;
    }
    pcudaError_t release(void* pointer, AllocationKind kind) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto status = kind == AllocationKind::Device ? __real_pcudaFree(pointer) : __real_pcudaFreeHost(pointer);
        const auto bytes = status == pcudaSuccess && pointer ? ledger_.freed(pointer, kind) : 0;
        write("free", kind, pointer, bytes, status, false);
        return status;
    }
private:
    std::FILE* log_ = nullptr;
    AllocationLedger ledger_;
    std::mutex mutex_;
    std::uint64_t fail_, device_attempt_ = 0;
    void write(const char* event, AllocationKind kind, void* pointer, std::uint64_t bytes,
               pcudaError_t status, bool injected) noexcept {
        const auto& device = ledger_.totals(AllocationKind::Device);
        const auto& pinned = ledger_.totals(AllocationKind::Pinned);
        std::fprintf(log_, "{\"event\":\"%s\",\"kind\":\"%s\",\"pointer\":\"%p\",\"bytes\":%llu,"
            "\"status\":%d,\"injected\":%s,\"device_attempt\":%llu,\"device_live\":%llu,"
            "\"pinned_live\":%llu,\"device_peak\":%llu,\"pinned_peak\":%llu,\"owners\":%zu",
            event, kind == AllocationKind::Device ? "device" : "pinned", pointer,
            static_cast<unsigned long long>(bytes), static_cast<int>(status), injected ? "true" : "false",
            static_cast<unsigned long long>(device_attempt_), static_cast<unsigned long long>(device.live),
            static_cast<unsigned long long>(pinned.live), static_cast<unsigned long long>(device.peak),
            static_cast<unsigned long long>(pinned.peak), ledger_.owners());
        writeVram(log_);
        std::fputs("}\n", log_);
        if (std::fflush(log_) != 0 || std::ferror(log_)) std::abort();
    }
};
Observer& observer() {
    static Observer value;
    return value;
}
/** @brief Не выпускать исключения через C ABI и не публиковать неполный ledger. */
template<class Action> pcudaError_t observed(const Action& action) noexcept {
    try { return action(observer()); }
    catch (const std::exception& error) {
        std::fprintf(stderr, "Allocation observer is invalid: %s\n", error.what());
        std::abort();
    }
}
} // namespace
} // namespace db::repair::memory

extern "C" {
pcudaError_t __wrap_pcudaAllocateDevice(void** pointer, std::size_t bytes) {
    return db::repair::memory::observed([&](auto& value) { return value.allocate(pointer, bytes, db::repair::memory::AllocationKind::Device); });
}
pcudaError_t __wrap_pcudaAllocateHost(void** pointer, std::size_t bytes) {
    return db::repair::memory::observed([&](auto& value) { return value.allocate(pointer, bytes, db::repair::memory::AllocationKind::Pinned); });
}
pcudaError_t __wrap_pcudaFree(void* pointer) {
    return db::repair::memory::observed([&](auto& value) { return value.release(pointer, db::repair::memory::AllocationKind::Device); });
}
pcudaError_t __wrap_pcudaFreeHost(void* pointer) {
    return db::repair::memory::observed([&](auto& value) { return value.release(pointer, db::repair::memory::AllocationKind::Pinned); });
}
}
