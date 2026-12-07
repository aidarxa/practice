#include "rowref_state.h"
#include "core/module_contract_v2.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <thread>

namespace db::repair::rows {
namespace {
thread_local FetchStats last_stats;
struct Session {
    std::thread::id thread = std::this_thread::get_id();
    std::map<std::string, PageSpec> specs;
    std::string active_key, pool_key, workspace_key;
    Owners references, pages;
    std::shared_ptr<LoadedKernelModule> module;
    ParameterValues parameters;
    FetchStats stats;
    bool ready = false;
};
std::unordered_map<ExecutionContext*, std::unique_ptr<Session>>& sessions() {
    static const auto thread = std::this_thread::get_id();
    if (thread != std::this_thread::get_id()) throw std::runtime_error("R1 standalone registry requires one thread");
    static std::unordered_map<ExecutionContext*, std::unique_ptr<Session>> value;
    return value;
}
Session& session(ExecutionContext& context) {
    auto& owner = sessions()[&context];
    if (!owner) owner = std::make_unique<Session>();
    if (owner->thread != std::this_thread::get_id()) throw std::runtime_error("R1 context requires one owning thread");
    return *owner;
}
bool enabled() {
    const auto* value = std::getenv("CRYSTAL_REPAIR_ROWREFS");
    if (!value || std::string_view(value) == "off") return false;
    if (std::string_view(value) == "on") return true;
    throw std::runtime_error("Unknown CRYSTAL_REPAIR_ROWREFS");
}
void transfer(Owners& from, Owners& to, const std::string& name) {
    auto node = from.extract(name);
    if (node.empty() || !node.mapped()) throw std::runtime_error("R1 result lost an allocation owner: " + name);
    to.emplace(name, std::move(node.mapped()));
}
}
void begin(ExecutionContext& context) {
    auto& state = session(context);
    state.ready = false;
    state.references.clear();
    state.module.reset();
    state.parameters.clear();
    state.stats = {};
    last_stats = {};
    if (!context.config_.reuse_scratch_buffers) state.pages.clear();
}
void detach(ExecutionContext* context) noexcept { sessions().erase(context); }
void prepareWorkspace(ExecutionContext& context, const std::string& identity) {
    auto& state = session(context);
    if (state.workspace_key == identity) return;
    state.pages.clear();
    state.pool_key.clear();
    state.workspace_key = identity;
}
void prepare(ExecutionContext& context, PlannedQuery& query, const OperatorNode& root, const Catalog& catalog) {
    if (!enabled()) return;
    if (context.config_.jit_overlap_experiment) throw std::runtime_error("R1 experiment does not accept overlap");
    auto spec = splitProjection(query, root, catalog);
    if (spec) {
        const auto key = spec->key;
        session(context).specs.emplace(key, std::move(*spec));
    }
}
bool available(ExecutionContext& context) { return session(context).ready; }
bool isReference(const PlanBuffer& buffer) { return buffer.external_name.rfind(referencePrefix, 0) == 0; }
BufferView referenceView(ExecutionContext& context, const PlanBuffer& buffer) {
    auto& owner = session(context).references.at(buffer.name);
    return {owner->data(), owner->capacity() / abi2::kernelTypeBytes(buffer.type)};
}
const FetchStats& fetchStats(ExecutionContext& context) { return session(context).stats; }
FetchStats lastFetchStats() { return last_stats; }
ActiveRun::ActiveRun(ExecutionContext& context, const ExecutionPlan& plan, const ParameterValues& parameters,
                     const LoadedKernels* kernels)
    : context_(context), plan_(plan), parameters_(parameters), kernels_(kernels) {}
void ActiveRun::start(Owners& owners) {
    const auto index = pageKernel(plan_);
    if (!index) {
        auto& state = session(context_);
        state.pages.clear();
        state.pool_key.clear();
        return;
    }
    if (!kernels_) throw std::runtime_error("R1 requires the ordinary loaded-modules path");
    owners_ = &owners;
    auto& state = session(context_);
    const auto& key = plan_.kernels[*index].name;
    if (isPageExecution(plan_)) {
        if (!state.ready || state.active_key != key) throw std::runtime_error("R1 page has no ready references");
        for (auto& owner : state.pages) owners.emplace(owner.first, std::move(owner.second));
        state.pages.clear();
    }
}
void ActiveRun::commit(Owners& owners) {
    const auto index = pageKernel(plan_);
    if (!index) return;
    auto& state = session(context_);
    const auto& key = plan_.kernels[*index].name;
    const auto& spec = state.specs.at(key);
    if (isPageExecution(plan_)) {
        for (const auto& name : spec.values) transfer(owners, state.pages, name);
        for (const auto& name : spec.validity) transfer(owners, state.pages, name);
    } else {
        if (state.pool_key != key) state.pages.clear();
        state.pool_key = state.active_key = key;
        for (const auto& name : spec.references) {
            const auto& declaration = *std::find_if(spec.plan.buffers.begin(), spec.plan.buffers.end(),
                [&](const auto& value) { return value.name == name; });
            const auto& allocation = owners.at(name);
            if (allocation->capacity() / abi2::kernelTypeBytes(declaration.type) < context_.result_row_count_)
                throw std::runtime_error("R1 reference owner is shorter than the logical result");
            transfer(owners, state.references, name);
        }
        state.parameters = parameters_;
        state.module = kernels_->at(*index);
        state.ready = true;
        // executePlan уже завершил GPU-работу. Остаются только вынесенные row IDs;
        // счётчики JOIN/отбора больше не нужны при получении порций.
        owners.clear();
    }
    committed_ = true;
}
ActiveRun::~ActiveRun() noexcept {
    if (owners_ && !committed_) owners_->clear();
}

// Реализация получения CPU-ответа отдельно: она не участвует в выборе плана.
namespace detail {
const PageSpec& spec(ExecutionContext& context) {
    auto& state = session(context);
    return state.specs.at(state.active_key);
}
Owners& pages(ExecutionContext& context) { return session(context).pages; }
LoadedKernels kernels(ExecutionContext& context) { return {session(context).module}; }
const ParameterValues& parameters(ExecutionContext& context) { return session(context).parameters; }
FetchStats& stats(ExecutionContext& context) { return session(context).stats; }
void finish(ExecutionContext& context) {
    auto& state = session(context);
    last_stats = state.stats;
    state.ready = false;
    state.references.clear();
    state.module.reset();
    if (!context.config_.reuse_scratch_buffers) state.pages.clear();
}
}
}
