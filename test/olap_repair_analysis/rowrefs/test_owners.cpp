/** @file @brief Настоящие владельцы R1 с прежним host fake PCUDA, без GPU-ядра. */
#include "rowref_state.h"
#include "host_fixture.h"
#include "../../pcuda_stage3/fake_pcuda.h"
#include "../test_main.h"
#include "core/module_contract_v2.h"
#include <algorithm>
#include <cstdlib>

namespace db::repair::rows::detail { void finish(ExecutionContext&); }
namespace {
using namespace db;
using namespace db::repair::rows;
using namespace db::repair::rows::tests;
void requireOwner(bool value) { if (!value) throw std::runtime_error("R1 allocation owner contract failed"); }
class Fixture {
public:
    std::shared_ptr<DeviceRuntime> runtime;
    ExecutionContext context;
    Catalog tables = catalog();
    Example sample = example(sql, tables);
    PageSpec spec;
    LoadedKernels loaded;
    Owners owners;
    Fixture() {
        CrystalConfig config;
        config.device_name = "Test GPU";
        runtime = std::make_shared<DeviceRuntime>(config);
        context.runtime_ = runtime;
        context.config_ = config;
        context.config_.reuse_scratch_buffers = true;
        context.result_row_count_ = 3;
        auto copy = sample.query;
        spec = *splitProjection(copy, *sample.prepared.query.plan, tables);
        begin(context);
        prepare(context, sample.query, *sample.prepared.query.plan, tables);
        prepareWorkspace(context, "first");
        loaded.resize(sample.query.plan.kernels.size());
    }
    ~Fixture() { detach(&context); }
    std::uint32_t type(const std::string& name) const {
        return std::find_if(spec.plan.buffers.begin(), spec.plan.buffers.end(),
            [&](const auto& value) { return value.name == name; })->type;
    }
    void allocate(const std::string& name, std::uint64_t count) {
        auto& owner = owners[name];
        if (!owner) owner = std::make_unique<DynamicDeviceBuffer<std::uint8_t>>(runtime, 0);
        owner->ensureCapacity(checkedSizeMultiply(count, abi2::kernelTypeBytes(type(name))));
    }
    void references() {
        for (const auto& name : spec.references) allocate(name, 3);
        owners["unused"] = std::make_unique<DynamicDeviceBuffer<std::uint8_t>>(runtime, 7);
        ActiveRun run(context, sample.query.plan, sample.prepared.parameters, &loaded);
        run.start(owners);
        runtime->wait();
        run.commit(owners);
    }
    void page() {
        LoadedKernels page_loaded(1);
        ActiveRun run(context, spec.plan, sample.prepared.parameters, &page_loaded);
        run.start(owners);
        for (const auto& name : spec.values) allocate(name, 2);
        for (const auto& name : spec.validity) allocate(name, 2);
        runtime->wait();
        run.commit(owners);
    }
};
void ownersSurviveUntilFetchAndWorkspaceDoesNotAccumulate() {
    Fixture fixture;
    fixture.references();
    requireOwner(available(fixture.context) && fixture.owners.empty());
    for (const auto& declaration : fixture.spec.plan.buffers) {
        if (!isReference(declaration)) continue;
        const auto view = referenceView(fixture.context, declaration);
        requireOwner(view.data && view.elements >= 3);
    }
    fixture.page();
    const auto live = fake_pcuda::allocations();
    fixture.page();
    requireOwner(fake_pcuda::allocations() == live && fixture.owners.empty());
    detail::finish(fixture.context);
    requireOwner(!available(fixture.context) && fake_pcuda::allocations() == 2 * fixture.spec.values.size());
    prepareWorkspace(fixture.context, "second");
    requireOwner(fake_pcuda::allocations() == 0);
}
void failedPageCanBeDrainedAndRetried() {
    Fixture fixture;
    fixture.references();
    try {
        LoadedKernels page_loaded(1);
        ActiveRun run(fixture.context, fixture.spec.plan, fixture.sample.prepared.parameters, &page_loaded);
        run.start(fixture.owners);
        fake_pcuda::failAllocation();
        fixture.allocate(fixture.spec.values.front(), 2);
        throw std::logic_error("Expected allocation failure");
    } catch (const std::runtime_error&) {}
    requireOwner(fixture.owners.empty());
    detail::finish(fixture.context);
    requireOwner(fake_pcuda::allocations() == 0);
    begin(fixture.context); // immutable prepared spec remains, no repeated lowering
    fixture.references();
    fixture.page();
    detail::finish(fixture.context);
    prepareWorkspace(fixture.context, "third");
    requireOwner(fake_pcuda::allocations() == 0);
}
void shortReferencesNeverPublishAReadyResult() {
    Fixture fixture;
    for (std::size_t i = 0; i < fixture.spec.references.size(); ++i)
        fixture.allocate(fixture.spec.references[i], i ? 1 : 3);
    try {
        ActiveRun run(fixture.context, fixture.sample.query.plan, fixture.sample.prepared.parameters, &fixture.loaded);
        run.start(fixture.owners);
        run.commit(fixture.owners);
        throw std::logic_error("Expected short reference rejection");
    } catch (const std::runtime_error&) {}
    requireOwner(!available(fixture.context) && fixture.owners.empty());
    begin(fixture.context);
    requireOwner(fake_pcuda::allocations() == 0);
}
void ordinaryPlanDoesNotRetainOldPageOwners() {
    Fixture fixture;
    fixture.references();
    fixture.page();
    detail::finish(fixture.context);
    ExecutionPlan ordinary;
    LoadedKernels empty;
    ActiveRun run(fixture.context, ordinary, fixture.sample.prepared.parameters, &empty);
    run.start(fixture.owners);
    run.commit(fixture.owners);
    requireOwner(fake_pcuda::allocations() == 0);
}
}
int r1OwnerChecks() {
    setenv("CRYSTAL_REPAIR_ROWREFS", "on", 1);
    return db::repair::tests::run({ownersSurviveUntilFetchAndWorkspaceDoesNotAccumulate, failedPageCanBeDrainedAndRetried,
                                 shortReferencesNeverPublishAReadyResult, ordinaryPlanDoesNotRetainOldPageOwners},
                                "R1 host allocation owner checks passed");
}
#ifndef CRYSTAL_R1_COMBINED_HOST_TESTS
int main() { return r1OwnerChecks(); }
#endif
