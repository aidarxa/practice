/** @file @brief Малая проверка GPU-доступа к закреплённой памяти CPU через PCUDA.
 * Обычная device-память с CPU не разыменовывается. Это не замер скорости.
 */
#include "core/device_buffer.h"
#include <pcuda.hpp>
#include <iostream>

int main() {
    try {
        const auto runtime = std::make_shared<db::DeviceRuntime>(db::loadCrystalConfig());
        constexpr unsigned count = 16384;
        const auto bytes = db::checkedSizeMultiply(count, sizeof(int));
        db::RuntimeAllocation host(runtime, bytes, db::MemoryKind::Pinned);
        db::DynamicDeviceBuffer<int> mirror(runtime, count);
        auto* shared = static_cast<int*>(host.data());
        auto* device = mirror.data();
        for (unsigned i = 0; i < count; ++i) shared[i] = static_cast<int>(i) - 17;
        runtime->validateLaunch({{count / 128, 1, 1}, {128, 1, 1}, 0});
        db::checkPcudacall(pcudaParallelFor(dim3(count / 128), dim3(128), 0, runtime->stream(), [=] {
            const auto i = static_cast<unsigned>(blockIdx.x * blockDim.x + threadIdx.x);
            const auto value = shared[i] * 3 + 5;
            shared[i] = value;
            device[i] = value;
        }), "probe pinned CPU memory from GPU");
        runtime->wait();
        std::vector<int> copied;
        mirror.copyToHost(copied, count);
        for (unsigned i = 0; i < count; ++i) {
            const auto wanted = (static_cast<int>(i) - 17) * 3 + 5;
            if (shared[i] != wanted || copied.at(i) != wanted)
                throw std::runtime_error("CPU/GPU pinned-memory payload mismatch");
        }
        std::cout << "{\"device\":\"" << runtime->properties().name << "\",\"values\":" << count
                  << ",\"bytes\":" << bytes << ",\"cpu_initialized\":true,\"gpu_wrote_host\":true,"
                  << "\"cpu_read_after_wait\":true,\"device_mirror_matches\":true,"
                  << "\"scope\":\"support probe, not throughput or CPU access to private VRAM\"}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
