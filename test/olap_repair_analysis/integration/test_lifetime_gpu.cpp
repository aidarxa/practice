/** @file @brief Actual PCUDA ownership on success, pending-work rejection and retry.
 * No kernel/compiler substitution: service-only plans exercise the production backend.
 */
#include "core/pcuda_plan_runtime.h"
#include <iostream>

namespace {
using namespace db;
void require(bool value) {
    if (!value) throw std::runtime_error("Integrated scratch lifetime mismatch");
}
ExecutionPlan scratchPlan() {
    ExecutionPlan plan;
    plan.kernels.push_back({"text_control", {}});
    for (const auto* name : {"a", "b", "c"})
        plan.buffers.push_back({name, DB_TYPE_UINT64, BufferRole::Scratch, ""});
    return plan;
}
void run(const ExecutionPlan& plan, ExecutionContext& context) {
    const KernelLookup unused = [](size_t) -> std::shared_ptr<LoadedKernelModule> {
        throw std::logic_error("Service-only fixture must not launch a kernel");
    };
    executePcudaplan(plan, {}, unused, context);
}
void retry(bool reuse) {
    ExecutionContext context;
    context.config_ = loadCrystalConfig();
    context.config_.reuse_scratch_buffers = reuse;
    context.runtime_ = std::make_shared<DeviceRuntime>(context.config_);
    auto plan = scratchPlan();
    plan.steps = {EnsureBuffer{"a", 512}, FillBuffer{"a", 0, 512, 3}, EnsureBuffer{"b", 1},
                  CopyBuffer{"b", "a", 0, 0, 1}, ReadScalar{"value", "b", 0},
                  EnsureBuffer{"a", 1}, FillBuffer{"a", 0, 1, 0}, EnsureBuffer{"c", 1},
                  PublishResult{equal(variable("value"), 0x0303030303030303ULL), 0, true, 0}};
    run(plan, context);
    require(context.result_row_count_ == 1 && context.plan_scratch_buffers_.empty());
    require(context.runtime_->residentDeviceBytes() == 0);

    const auto normal = context.config_;
    context.config_.memory_guard_reserve_fraction = 0;
    context.config_.memory_guard_reserve_bytes = context.runtime_->properties().totalGlobalMem - 8192;
    auto pressure = scratchPlan();
    pressure.steps = {EnsureBuffer{"a", 512}, FillBuffer{"a", 0, 512, 3},
                      EnsureBuffer{"b", 512}, FillBuffer{"b", 0, 512, 0}};
    // Either allocation fits alone, but both do not. This checks the release
    // boundary, not just eventual teardown of all owners.
    run(pressure, context);
    require(context.plan_scratch_buffers_.empty() && context.runtime_->residentDeviceBytes() == 0);
    context.config_ = normal;

    auto pending = scratchPlan();
    pending.steps = {EnsureBuffer{"a", 512}, FillBuffer{"a", 0, 512, 3}, Require{0, "intentional rejection"}};
    bool rejected = false;
    try { run(pending, context); } catch (const std::runtime_error& error) {
        require(std::string(error.what()) == "intentional rejection");
        rejected = true;
    }
    require(rejected && context.plan_scratch_buffers_.empty() && context.runtime_->residentDeviceBytes() == 0);

    context.config_.memory_guard_reserve_fraction = 0;
    context.config_.memory_guard_reserve_bytes = context.runtime_->properties().totalGlobalMem - 128;
    auto refused = scratchPlan();
    refused.steps = {EnsureBuffer{"a", 1}, FillBuffer{"a", 0, 1, 0}, EnsureBuffer{"b", 1024},
                     CopyBuffer{"b", "a", 0, 0, 1}};
    rejected = false;
    try { run(refused, context); } catch (const std::runtime_error& error) {
        require(std::string(error.what()).find("Insufficient GPU memory") != std::string::npos);
        rejected = true;
    }
    require(rejected && context.plan_scratch_buffers_.empty() && context.runtime_->residentDeviceBytes() == 0);
    context.config_ = normal;
    run(plan, context);
    require(context.result_row_count_ == 1 && context.runtime_->residentDeviceBytes() == 0);

    auto original = scratchPlan();
    original.steps = {EnsureBuffer{"a", 1}, FillBuffer{"a", 0, 1, 0}, Loop{0, {}, 1}};
    run(original, context);
    require(context.plan_scratch_buffers_.empty() != reuse);
    context.plan_scratch_buffers_.clear();
    require(context.runtime_->residentDeviceBytes() == 0 && context.runtime_->residentPinnedBytes() == 0);
}
}
int main() try {
    retry(false);
    retry(true);
    std::cout << "Integrated PCUDA lifetime, refusal/retry and original loop ownership passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
