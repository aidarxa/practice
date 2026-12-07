/** @file
 * @brief Диагностика настоящего materializer с безопасной выдачей самих индексов.
 * @details В отдельной копии сохранённого модуля только два чтения результата
 * заменяются выдачей номера группы и номера строки. По подозрительному индексу
 * память не читается. Семь заранее заданных групп нужны только для диагностики
 * компиляции; они не заменяют проверки запросов на полном SF10.
 */
#include "core/module_cache.h"
#include "core/pcuda_runtime.h"
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
constexpr std::size_t groups = 7;
using Arguments = std::array<KernelArgumentV2, 11>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void buffer(Arguments& arguments, std::size_t slot,
            const db::RuntimeAllocation& allocation, std::size_t elements) {
    arguments.at(slot).data = allocation.data();
    arguments.at(slot).element_count = elements;
}

KernelInvocationV2 invocation(const Arguments& arguments, db::DeviceRuntime& runtime) {
    KernelInvocationV2 call{};
    call.abi_version = DB_MODULE_ABI_V2_VERSION;
    call.struct_size = sizeof(call);
    call.backend = DB_BACKEND_PCUDA;
    call.stream = runtime.stream();
    call.arguments = arguments.data();
    call.argument_count = arguments.size();
    call.launch = {{1, 1, 1}, {128, 1, 1}, 0};
    return call;
}

std::vector<KernelArgumentSchemaV2> schema() {
    std::vector<KernelArgumentSchemaV2> result(11, {DB_ARG_SCALAR, DB_TYPE_UINT64, DB_ACCESS_READ, 0});
    for (std::size_t i = 0; i < 5; ++i)
        result[i] = {DB_ARG_BUFFER, i < 2 ? DB_TYPE_INT64 : DB_TYPE_UINT64, DB_ACCESS_READ_WRITE, 0};
    result[9] = {DB_ARG_PARAMETER, DB_TYPE_INT64, DB_ACCESS_READ, DB_ARG_NULLABLE};
    return result;
}

bool check(db::LoadedKernelModule& module, db::DeviceRuntime& runtime,
           Arguments arguments, std::int64_t threshold, bool parameter_present) {
    arguments[9].value.i64 = threshold;
    arguments[9].valid = parameter_present;
    const auto call = invocation(arguments, runtime);
    KernelErrorV2 error{sizeof(KernelErrorV2), 0, 0, {}};
    require(module.launch()(&call, &error) == DB_KERNEL_OK, error.message);
    std::array<std::uint64_t, groups> actual{};
    std::uint64_t count = 0;
    runtime.copyAsync(&count, arguments[2].data, sizeof(count));
    runtime.copyAsync(actual.data(), arguments[0].data, sizeof(actual));
    runtime.wait();
    std::vector<std::uint64_t> expected;
    for (std::size_t g = 0; g < groups; ++g)
        if (parameter_present && static_cast<std::int64_t>(1000 + g) > threshold)
            expected.push_back(g);
    std::cout << "threshold=" << threshold << " parameter_present=" << parameter_present
              << " count=" << count << " expected_count=" << expected.size() << '\n';
    require(count <= groups, "Число групп вышло за размер диагностического ответа");
    bool correct = count == expected.size();
    for (std::size_t row = 0; row < count; ++row) {
        std::cout << "row=" << row << " group=" << actual[row] << '\n';
        correct &= row < expected.size() && actual[row] == expected[row];
    }
    return correct;
}

bool probe(const std::string& path, const std::string& identity) {
    db::CrystalConfig config;
    if (const auto* name = std::getenv("CRYSTAL_DEVICE_NAME")) config.device_name = name;
    const auto runtime = std::make_shared<db::DeviceRuntime>(config);
    db::RuntimeAllocation first(runtime, groups * sizeof(std::uint64_t));
    db::RuntimeAllocation second(runtime, groups * sizeof(std::uint64_t));
    db::RuntimeAllocation count(runtime, sizeof(std::uint64_t));
    db::RuntimeAllocation result(runtime, groups * 2 * sizeof(std::uint64_t));
    db::RuntimeAllocation flags(runtime, sizeof(std::uint64_t));
    std::array<std::uint64_t, groups * 2> values{};
    for (std::size_t g = 0; g < groups; ++g) {
        values[2 * g] = 1992 + g;
        values[2 * g + 1] = 1000 + g;
    }
    const std::uint64_t valid = (1ULL << (2 * groups)) - 1;
    runtime->copyAsync(result.data(), values.data(), sizeof(values));
    runtime->copyAsync(flags.data(), &valid, sizeof(valid));
    db::ModuleCounters counters;
    db::LoadedKernelModule module({path, {}}, identity, counters, schema());
    module.retainCompletion(runtime.get(), [runtime] { runtime->waitNoThrow(); });
    const auto& descriptor = *module.descriptor();
    require(descriptor.argument_count == 11, "Диагностическая схема изменилась");
    Arguments arguments{};
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        arguments[i].schema = descriptor.arguments[i];
        arguments[i].valid = 1;
    }
    buffer(arguments, 0, first, groups);
    buffer(arguments, 1, second, groups);
    buffer(arguments, 2, count, 1);
    buffer(arguments, 3, result, values.size());
    buffer(arguments, 4, flags, 1);
    arguments[5].value.u64 = groups;
    arguments[6].value.u64 = groups;
    arguments[7].value.u64 = 2;
    arguments[8].value.u64 = 2;
    arguments[10].value.u64 = 1;
    bool correct = true;
    for (const auto threshold : {999, 1003, 1006})
        correct &= check(module, *runtime, arguments, threshold, true);
    correct &= check(module, *runtime, arguments, 999, false);
    return correct;
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 3, "Нужны путь к безопасному модулю и его идентификатор");
        return probe(argv[1], argv[2]) ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
