/** @file @brief Real PCUDA workspace ownership across plan changes and failed executions. */
#include "core/pcuda_plan_runtime.h"
#include "core/pcuda_plan_services.h"
#include "core/text_fetch.h"
#include <iostream>

namespace {
using namespace db;
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void initialize(ExecutionContext& context) {
    context.config_ = loadCrystalConfig();
    context.config_.reuse_scratch_buffers = true;
    context.runtime_ = std::make_shared<DeviceRuntime>(context.config_);
    context.result_buffer_ = std::make_unique<DynamicDeviceBuffer<unsigned long long>>(context.runtime_, 0);
    context.result_validity_buffer_ = std::make_unique<DynamicDeviceBuffer<uint64_t>>(context.runtime_, 0);
    LoadedDeviceColumn base;
    base.values = std::make_unique<DynamicDeviceBuffer<int>>(context.runtime_, 256);
    context.base_columns_.emplace("base", std::move(base));
    preparePcudaplanResult(context, 1, "plan-A");
}
void populateServices(ExecutionContext& context) {
    const auto runtime = context.runtime_;
    DynamicDeviceBuffer<int> counts(runtime, 4096), offsets(runtime, 4096);
    counts.copyFromHost(std::vector<int>(4096, 1));
    context.prefix_service_ = std::make_shared<PlanPrefixService>(runtime);
    require(context.prefix_service_->run(offsets.data(), counts.data(), DB_TYPE_INT32, 4096) == 4096,
            "independent prefix total");
    DynamicDeviceBuffer<uint8_t> bytes(runtime, 1);
    bytes.copyFromHost(std::vector<uint8_t>{'x'});
    DynamicDeviceBuffer<TextView> views(runtime, 64);
    views.copyFromHost(std::vector<TextView>(64, TextView{bytes.data(), 1}));
    context.text_fetch_ = std::make_shared<TextFetch>(runtime);
    require(context.text_fetch_->read(views.data(), nullptr, 64, 0, 64) == std::vector<std::string>(64, "x"),
            "independent Text fetch");
    context.getScratchUInt64Buffer("__sparse_result_values", 1024);
    context.getScratchIntBuffer("service_int", 1024);
    context.result_columns_={{LogicalType::Int64,0,false}};
    context.ensureColumnarResultCapacity(1,1024);
    context.text_parameter_arena_=std::make_unique<DynamicDeviceBuffer<uint8_t>>(runtime,32);
}
void switchedPlan() {
    ExecutionContext context;
    initialize(context);
    populateServices(context);
    const auto retained = context.runtime_->residentDeviceBytes();
    auto* prefix = context.prefix_service_.get();
    auto* fetch = context.text_fetch_.get();
    { QueryWorkspaceGuard successful(context); }
    preparePcudaplanResult(context, 1, "plan-A");
    require(context.prefix_service_.get() == prefix && context.text_fetch_.get() == fetch &&
                context.runtime_->residentDeviceBytes() == retained,
            "compatible repeat must retain reusable services");
    preparePcudaplanResult(context, 1, "plan-B");
    require(!context.prefix_service_ && !context.text_fetch_ &&
                context.scratch_i32_buffers_.empty() && context.scratch_u64_buffers_.empty(),
            "plan switch retained old service workspace");
    require(context.base_columns_.at("base").values->capacity() == 256,
            "base columns must survive workspace eviction");
    require(context.runtime_->residentDeviceBytes() == 256 * sizeof(int) + 2 * sizeof(uint64_t),
            "plan switch must leave only base and current result owners");
}
void failedPlan(bool staged) {
    ExecutionContext context;
    initialize(context);
    populateServices(context);
    ExecutionPlan plan;
    plan.buffers.push_back({"scratch", DB_TYPE_UINT64, BufferRole::Scratch, ""});
    // Keep the conservative loop path: M1 must not be extended to loops to pass.
    plan.steps = {Loop{0, {}, 1}, EnsureBuffer{"scratch", 512},
                  FillBuffer{"scratch", 0, 512, 3}, Require{0, "intentional failure"}};
    bool rejected = false;
    try {
        const KernelLookup unused=[](size_t) -> std::shared_ptr<LoadedKernelModule> {
            throw std::logic_error("service plan must not request a module");
        };
        if (staged) executePcudaplan(plan, {}, unused, context);
        else executePcudaplan(plan, {}, LoadedKernels{}, context);
    }
    catch (const std::runtime_error& error) {
        require(std::string(error.what()) == "intentional failure", "original failure must survive cleanup");
        rejected = true;
    }
    require(rejected && context.plan_scratch_buffers_.empty() && !context.prefix_service_ &&
                !context.text_fetch_ && context.scratch_u64_buffers_.empty(),
            "failed execution retained reclaimable workspace");
    require(context.runtime_->residentDeviceBytes() == 256 * sizeof(int),
            "failure cleanup must retain base columns only");
    preparePcudaplanResult(context, 1, "plan-A");
    require(context.result_buffer_ && context.result_validity_buffer_,
            "same-plan retry must recreate result owners");
}
void memoryPressure() {
    ExecutionContext context;
    initialize(context);
    populateServices(context);
    const auto normal=context.config_;
    context.config_.memory_guard_reserve_fraction=0;
    context.config_.memory_guard_reserve_bytes=context.runtime_->properties().totalGlobalMem-65536;
    // The old generation exceeds the new budget, but base + B fit.
    // Eviction must precede even the policy's zero-additional-byte check.
    preparePcudaplanResult(context,4096,"plan-B");
    require(context.runtime_->residentDeviceBytes()==50944,"reclaim before B's memory guard");
    context.config_=normal;
    preparePcudaplanResult(context,1,"plan-A");
    require(context.runtime_->residentDeviceBytes()==1040,"return after pressure retained old B");
}
void failedFetch() {
    ExecutionContext context;
    initialize(context);
    populateServices(context);
    bool rejected=false;
    try {
        QueryWorkspaceGuard cleanup(context);
        context.result_buffer_->zero();
        throw std::runtime_error("controlled fetch failure");
    } catch (const std::runtime_error& error) {
        rejected=std::string(error.what())=="controlled fetch failure";
    }
    require(rejected && context.runtime_->residentDeviceBytes()==1024,
            "fetch failure retained result/service owners");
    preparePcudaplanResult(context,1,"plan-A");
    require(context.runtime_->residentDeviceBytes()==1040,"retry after fetch failure");
}
}
int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("expected switch, failure, pressure or fetch");
    const std::string mode = argv[1];
    if (mode == "switch") switchedPlan();
    else if (mode == "failure") { failedPlan(false); failedPlan(true); }
    else if (mode == "pressure") memoryPressure();
    else if (mode == "fetch") failedFetch();
    else throw std::runtime_error("unknown test");
    std::cout << "PCUDA workspace " << mode << " passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
