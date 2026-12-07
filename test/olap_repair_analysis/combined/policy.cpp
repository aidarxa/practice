#include "policy.h"
#include <algorithm>

namespace db::repair::combined {
bool directTextPlan(const ExecutionPlan& plan) {
    if (plan.kernels.empty()) return false;
    for (const auto& kernel : plan.kernels)
        if (kernel.name.rfind("text_", 0) != 0) return false;
    for (const auto& buffer : plan.buffers)
        if (buffer.role == BufferRole::Alias) return false;
    return std::none_of(plan.steps.begin(), plan.steps.end(), [](const PlanStep& step) {
        return std::holds_alternative<AliasBuffer>(step.operation) ||
               std::holds_alternative<Branch>(step.operation) ||
               std::holds_alternative<Loop>(step.operation);
    });
}
bool releaseAllowed(const ExecutionPlan& plan, memory::Variant variant) {
    return memory::releases(variant) && directTextPlan(plan);
}
void apply(PlannedQuery& query, const AggregateNode* aggregate, const OperatorNode& root,
           const Catalog& catalog, memory::Variant variant) {
    auto result = withHavingVariant(query, root, catalog, HavingVariant::RecordValueFlags);
    if (memory::boundsGroups(variant) && directTextPlan(result.plan))
        memory::boundGroupCapacity(result, aggregate, catalog);
    query = std::move(result);
}
}
