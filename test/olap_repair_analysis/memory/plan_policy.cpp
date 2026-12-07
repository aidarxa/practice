#include "plan_policy.h"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

namespace db::repair::memory {
namespace {
using Names = std::vector<std::string>;

/** @brief Явный закрытый перечень ссылок; новый вид операции требует проверки. */
struct References {
    const ExecutionPlan& plan;
    Names operator()(const SetScalar&) const { return {}; }
    Names operator()(const EnsureColumns&) const { return {}; }
    Names operator()(const PublishResult&) const { return {}; }
    Names operator()(const Require&) const { return {}; }
    Names operator()(const Wait&) const { return {}; }
    Names operator()(const FillBuffer& op) const { return {op.buffer}; }
    Names operator()(const ReadScalar& op) const { return {op.buffer}; }
    Names operator()(const HostReduce& op) const { return {op.buffer}; }
    Names operator()(const SelectRadixBucket& op) const { return {op.buffer}; }
    Names operator()(const CopyBuffer& op) const { return {op.source, op.destination}; }
    Names operator()(const HostPrefix& op) const { return {op.counts, op.offsets}; }
    Names operator()(const DevicePrefix& op) const { return {op.counts, op.offsets}; }
    Names operator()(const EnsureBuffer&) const { return {}; }
    Names operator()(const AliasBuffer&) const { return unsupported(); }
    Names operator()(const Branch&) const { return unsupported(); }
    Names operator()(const Loop&) const { return unsupported(); }
    Names operator()(const LaunchKernel& op) const {
        Names result;
        for (const auto& argument : plan.kernels.at(op.kernel).arguments)
            if (const auto* name = std::get_if<std::string>(&argument.value)) result.push_back(*name);
        return result;
    }
    static Names unsupported() {
        throw std::runtime_error("M1 release experiment requires a straight plan without aliases/branches/loops");
    }
};

struct Generation { std::string buffer; std::size_t last; };
struct Usage {
    std::vector<Generation> generations;
    std::vector<EnsurePoint> ensures;
    std::map<std::string, std::size_t> active;
};

std::set<std::string> scratchNames(const ExecutionPlan& plan) {
    std::set<std::string> names;
    for (const auto& buffer : plan.buffers) {
        if (buffer.role == BufferRole::Alias) References::unsupported();
        if (buffer.role == BufferRole::Scratch && !names.insert(buffer.name).second)
            throw std::runtime_error("Duplicate scratch declaration in M1 experiment");
    }
    return names;
}

void ensure(Usage& usage, const EnsureBuffer& op, std::size_t step,
            const std::set<std::string>& scratch) {
    if (!scratch.count(op.buffer)) throw std::runtime_error("M1 Ensure does not name declared scratch");
    usage.active[op.buffer] = usage.generations.size();
    usage.generations.push_back({op.buffer, step});
    usage.ensures.push_back({op.buffer, step, {}});
}

void touch(Usage& usage, const std::string& name, std::size_t step,
           const std::set<std::string>& scratch) {
    if (!scratch.count(name)) return;
    const auto found = usage.active.find(name);
    if (found == usage.active.end()) throw std::runtime_error("M1 scratch is read before Ensure");
    usage.generations.at(found->second).last = step;
}

Usage uses(const ExecutionPlan& plan) {
    const auto scratch = scratchNames(plan);
    Usage result;
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
        const auto& operation = plan.steps[i].operation;
        if (const auto* op = std::get_if<EnsureBuffer>(&operation)) ensure(result, *op, i, scratch);
        else for (const auto& name : std::visit(References{plan}, operation)) touch(result, name, i, scratch);
    }
    return result;
}

bool textLowering(const ExecutionPlan& plan) {
    return std::all_of(plan.kernels.begin(), plan.kernels.end(),
        [](const auto& kernel) { return kernel.name.rfind("text_", 0) == 0; });
}

std::optional<std::uint64_t> sourceRowBound(const AggregateNode* aggregate, const Catalog& catalog) {
    if (!aggregate || aggregate->group_by_exprs.size() != 1) return {};
    const auto& key = *aggregate->group_by_exprs.front();
    if (key.getType() != ExprType::COLUMN_REF) return {};
    const auto& column = static_cast<const ColumnRefExpr&>(key);
    const auto rows = catalog.getTableMetadata(column.table_name).getSize();
    return std::max<std::uint64_t>(checkedSizeMultiply(rows, 2), 1);
}

SetScalar* capacityScalar(PlanBlock& steps) {
    SetScalar* capacity = nullptr;
    for (auto& step : steps) {
        auto* scalar = std::get_if<SetScalar>(&step.operation);
        if (!scalar || scalar->name.rfind("text_group_capacity_", 0) != 0) continue;
        if (capacity) throw std::runtime_error("Ambiguous Text group capacity in M1 experiment");
        capacity = scalar;
    }
    return capacity;
}
}

Variant parseVariant(std::string_view name) {
    if (name == "original") return Variant::Original;
    if (name == "release") return Variant::Release;
    if (name == "bound") return Variant::BoundGroups;
    if (name == "combined") return Variant::Combined;
    if (name == "rowids") return Variant::CompactRows;
    if (name == "rowids-combined") return Variant::CompactCombined;
    throw std::runtime_error("Unknown CRYSTAL_REPAIR_MEMORY_VARIANT");
}
Variant selectedVariant() {
    const auto* name = std::getenv("CRYSTAL_REPAIR_MEMORY_VARIANT");
    return name ? parseVariant(name) : Variant::Original;
}
bool releases(Variant variant) {
    return variant == Variant::Release || variant == Variant::Combined || variant == Variant::CompactCombined;
}
bool boundsGroups(Variant variant) {
    return variant == Variant::BoundGroups || variant == Variant::Combined || variant == Variant::CompactCombined;
}
std::uint32_t rowIdType(std::uint64_t source_rows, Variant variant) {
    const bool compact = variant == Variant::CompactRows || variant == Variant::CompactCombined;
    const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1;
    return compact && source_rows <= limit ? DB_TYPE_INT32 : DB_TYPE_UINT64;
}

std::vector<EnsurePoint> releaseSchedule(const ExecutionPlan& plan) {
    auto usage = uses(plan);
    for (const auto& generation : usage.generations) {
        const auto next = std::upper_bound(usage.ensures.begin(), usage.ensures.end(), generation.last,
            [](std::size_t last, const EnsurePoint& point) { return last < point.step; });
        if (next != usage.ensures.end()) next->release.push_back(generation.buffer);
    }
    return usage.ensures;
}
ReleaseCursor::ReleaseCursor(const ExecutionPlan& plan, bool enabled) : enabled_(enabled && textLowering(plan)) {
    if (enabled_) points_ = releaseSchedule(plan);
}
const std::vector<std::string>& ReleaseCursor::beforeEnsure(const std::string& name) {
    if (!enabled_) return empty_;
    const auto& point = points_.at(next_);
    if (point.buffer != name) throw std::runtime_error("M1 Ensure order differs from prepared schedule");
    ++next_;
    return point.release;
}

bool boundGroupCapacity(PlannedQuery& query, const AggregateNode* aggregate, const Catalog& catalog) {
    const auto bound = sourceRowBound(aggregate, catalog);
    if (!bound) return false;
    auto* capacity = capacityScalar(query.plan.steps);
    if (!capacity) return false;
    capacity->value = minimum(capacity->value, SizeExpr{*bound});
    return true;
}
void applyGroupExperiment(PlannedQuery& query, const AggregateNode* aggregate, const Catalog& catalog) {
    if (boundsGroups(selectedVariant())) boundGroupCapacity(query, aggregate, catalog);
}
} // namespace db::repair::memory
