#pragma once
/** @file @brief Владение row IDs и одной порцией только отдельной программы R1.
 * Один поток-владелец. Реестр привязан к ExecutionContext и удаляется при закрытии
 * отдельной БД; GPU-адреса не выходят в QueryResult.
 */
#include "page_plan.h"
#include "core/execution.h"
#include <unordered_map>

namespace db::repair::rows {
using Owners = std::unordered_map<std::string, std::unique_ptr<DynamicDeviceBuffer<std::uint8_t>>>;
struct FetchStats {
    bool used = false;
    std::uint64_t pages = 0, largest_page_rows = 0, cpu_preflight_bytes = 0;
    double materialize_ms = 0, copy_and_append_ms = 0;
};
void begin(ExecutionContext&);
void prepareWorkspace(ExecutionContext&, const std::string& identity);
void detach(ExecutionContext*) noexcept;
void prepare(ExecutionContext&, PlannedQuery&, const OperatorNode&, const Catalog&);
bool available(ExecutionContext&);
BufferView referenceView(ExecutionContext&, const PlanBuffer&);
bool isReference(const PlanBuffer&);
void fetch(QueryResult&, ExecutionContext&, const QueryFetchOptions&);
const FetchStats& fetchStats(ExecutionContext&);
FetchStats lastFetchStats();

class ActiveRun {
public:
    ActiveRun(ExecutionContext&, const ExecutionPlan&, const ParameterValues&, const LoadedKernels*);
    ~ActiveRun() noexcept;
    void start(Owners&);
    void commit(Owners&);
private:
    ExecutionContext& context_;
    const ExecutionPlan& plan_;
    const ParameterValues& parameters_;
    const LoadedKernels* kernels_;
    Owners* owners_ = nullptr;
    bool committed_ = false;
};
}
