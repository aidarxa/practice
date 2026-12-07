#include "core/text_plan_memory.h"
#include <algorithm>
#include <map>
#include <set>

namespace db { namespace text_plan {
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
namespace {
using Names = std::vector<std::string>;
/** @brief Closed list of storage references: a new operation must declare its borrowing. */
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
        throw std::logic_error("Text scratch lifetime requires a direct plan");
    }
};
struct Generation { std::string buffer; size_t last; };
struct Usage {
    std::vector<Generation> generations;
    std::vector<ScratchEnsurePoint> ensures;
    std::map<std::string, size_t> active;
};
std::set<std::string> scratchNames(const ExecutionPlan& plan) {
    std::set<std::string> names;
    for (const auto& buffer : plan.buffers)
        if (buffer.role == BufferRole::Scratch && !names.insert(buffer.name).second)
            throw std::logic_error("Duplicate Text scratch declaration");
    return names;
}
void ensure(Usage& usage, const EnsureBuffer& op, size_t step, const std::set<std::string>& scratch) {
    if (!scratch.count(op.buffer)) throw std::logic_error("Text Ensure does not name declared scratch");
    usage.active[op.buffer] = usage.generations.size();
    usage.generations.push_back({op.buffer, step});
    usage.ensures.push_back({op.buffer, step, {}});
}
void touch(Usage& usage, const std::string& name, size_t step, const std::set<std::string>& scratch) {
    if (!scratch.count(name)) return;
    const auto found = usage.active.find(name);
    if (found == usage.active.end()) throw std::logic_error("Text scratch is used before Ensure");
    usage.generations.at(found->second).last = step;
}
Usage uses(const ExecutionPlan& plan) {
    const auto scratch = scratchNames(plan);
    Usage result;
    for (size_t i = 0; i < plan.steps.size(); ++i) {
        const auto& operation = plan.steps[i].operation;
        if (const auto* op = std::get_if<EnsureBuffer>(&operation)) ensure(result, *op, i, scratch);
        else for (const auto& name : std::visit(References{plan}, operation)) touch(result, name, i, scratch);
    }
    return result;
}
std::vector<ScratchEnsurePoint> releaseSchedule(const ExecutionPlan& plan) {
    auto usage = uses(plan);
    for (const auto& generation : usage.generations) {
        const auto next = std::upper_bound(usage.ensures.begin(), usage.ensures.end(), generation.last,
            [](size_t last, const ScratchEnsurePoint& point) { return last < point.step; });
        if (next != usage.ensures.end()) next->release.push_back(generation.buffer);
    }
    return usage.ensures;
}
}
ScratchReleaseCursor::ScratchReleaseCursor(const ExecutionPlan& plan) : enabled_(directTextPlan(plan)) {
    if (enabled_) points_ = releaseSchedule(plan);
}
const std::vector<std::string>& ScratchReleaseCursor::beforeEnsure(const std::string& buffer) {
    if (!enabled_) return empty_;
    const auto& point = points_.at(next_);
    if (point.buffer != buffer) throw std::logic_error("Text Ensure order differs from prepared lifetime schedule");
    ++next_;
    return point.release;
}
}} // namespace db::text_plan
