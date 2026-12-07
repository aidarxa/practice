/** @file @brief Реальная оболочка с host fake allocator, без PCUDA/HIP runtime.
 * Проверяет пересылку, однократный синтетический отказ и явный журнал.
 */
#include <AdaptiveCpp/pcuda/pcuda_runtime.hpp>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
unsigned device_calls = 0, host_calls = 0, frees = 0;
void check(bool value) {
    if (!value) throw std::runtime_error("Public allocation observer forwarding check failed");
}
pcudaError_t heap(void** pointer, std::size_t bytes) {
    if (bytes == 29) return pcudaErrorInvalidValue;
    *pointer = std::malloc(bytes);
    return *pointer ? pcudaSuccess : pcudaErrorMemoryAllocation;
}
}
extern "C" {
pcudaError_t __real_pcudaAllocateDevice(void** pointer, std::size_t bytes) {
    ++device_calls;
    return heap(pointer, bytes);
}
pcudaError_t __real_pcudaAllocateHost(void** pointer, std::size_t bytes) {
    ++host_calls;
    return heap(pointer, bytes);
}
pcudaError_t __real_pcudaFree(void* pointer) {
    ++frees;
    std::free(pointer);
    return pcudaSuccess;
}
pcudaError_t __real_pcudaFreeHost(void* pointer) {
    ++frees;
    std::free(pointer);
    return pcudaSuccess;
}
pcudaError_t __wrap_pcudaAllocateDevice(void**, std::size_t);
pcudaError_t __wrap_pcudaAllocateHost(void**, std::size_t);
pcudaError_t __wrap_pcudaFree(void*);
pcudaError_t __wrap_pcudaFreeHost(void*);
}
int main(int argc, char** argv) {
    try {
        check(argc == 2);
        check(setenv("CRYSTAL_REPAIR_ALLOCATION_LOG", argv[1], 1) == 0);
        check(setenv("CRYSTAL_REPAIR_FAIL_DEVICE_ATTEMPT", "2", 1) == 0);
        void* a = nullptr;
        void* host = nullptr;
        void* rejected = nullptr;
        check(__wrap_pcudaAllocateDevice(&a, 11) == pcudaSuccess);
        check(__wrap_pcudaAllocateHost(&host, 19) == pcudaSuccess);
        check(__wrap_pcudaAllocateDevice(&rejected, 23) == pcudaErrorMemoryAllocation);
        check(!rejected && device_calls == 1 && host_calls == 1);
        check(__wrap_pcudaFree(a) == pcudaSuccess);
        check(__wrap_pcudaAllocateDevice(&rejected, 23) == pcudaSuccess);
        check(__wrap_pcudaFree(rejected) == pcudaSuccess);
        check(__wrap_pcudaFreeHost(host) == pcudaSuccess);
        check(__wrap_pcudaAllocateDevice(&a, 29) == pcudaErrorInvalidValue);
        check(__wrap_pcudaAllocateHost(&host, 29) == pcudaErrorInvalidValue);
        check(device_calls == 3 && host_calls == 2 && frees == 3);
        std::ifstream log(argv[1]);
        const std::string text{std::istreambuf_iterator<char>(log), {}};
        check(text.find("\"injected\":true") != std::string::npos);
        check(text.find("\"device_live\":0,\"pinned_live\":0") != std::string::npos);
        std::cout << "Public allocation observer forwarding checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
