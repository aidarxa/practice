#include "plan_policy.h"
#include "../test_main.h"
#include <iostream>
#include <limits>

namespace {
using namespace db;
using namespace db::repair::memory;
void require(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}
template<class Action> void rejects(const Action& action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected failure was not observed");
}
ExecutionPlan scratch() {
    ExecutionPlan plan;
    for (const auto* name : {"a", "b", "c"})
        plan.buffers.push_back({name, DB_TYPE_UINT64, BufferRole::Scratch, ""});
    return plan;
}
void referencesKeepOwners() {
    auto plan = scratch();
    plan.steps = {EnsureBuffer{"a", 9}, EnsureBuffer{"b", 9},
                  CopyBuffer{"b", "a", 0, 0, 9}, EnsureBuffer{"c", 1}};
    const auto schedule = releaseSchedule(plan);
    require(schedule.size() == 3, "Wrong Ensure count");
    require(schedule[1].release.empty(), "Copy source was released before Copy");
    require(schedule[2].release == std::vector<std::string>({"a", "b"}), "Dead owners were not scheduled");
    ReleaseCursor cursor(plan, true);
    require(cursor.beforeEnsure("a").empty(), "Unexpected first release");
    rejects([&] { cursor.beforeEnsure("c"); });
    require(cursor.beforeEnsure("b").empty(), "Rejected order changed the cursor");
    require(cursor.beforeEnsure("c") == schedule[2].release, "Cursor changed release set");
    ReleaseCursor control(plan, false);
    require(control.beforeEnsure("not-a-buffer").empty(), "Control mode changes original behavior");
}
void reusedSlotsAreDistinctGenerations() {
    auto plan = scratch();
    plan.steps = {EnsureBuffer{"a", 90}, FillBuffer{"a", 0, 90, 0},
                  EnsureBuffer{"a", 1}, FillBuffer{"a", 0, 1, 0}, EnsureBuffer{"b", 1}};
    const auto schedule = releaseSchedule(plan);
    require(schedule[1].release == std::vector<std::string>({"a"}), "Old large generation was retained");
    require(schedule[2].release == std::vector<std::string>({"a"}), "New generation was merged with old");
}
void kernelAndPrefixReferences() {
    auto plan = scratch();
    plan.kernels.push_back({"reader", {{"input", {DB_ARG_BUFFER, DB_TYPE_UINT64, DB_ACCESS_READ, 0}, std::string("a"), ""}}});
    plan.steps = {EnsureBuffer{"a", 9}, EnsureBuffer{"b", 9},
                  DevicePrefix{"a", "b", 9, "total"}, LaunchKernel{0, 1, 1, 0},
                  EnsureBuffer{"c", 1}};
    const auto schedule = releaseSchedule(plan);
    require(schedule[1].release.empty(), "Prefix input was released too soon");
    require(schedule[2].release == std::vector<std::string>({"a", "b"}), "Kernel value binding was not tracked");
    plan.steps = {EnsureBuffer{"a", 9}, EnsureBuffer{"b", 9},
                  DevicePrefix{"a", "b", 9, "total"}, EnsureBuffer{"c", 1},
                  LaunchKernel{0, 1, 1, 0}, EnsureBuffer{"b", 1}};
    const auto delayed = releaseSchedule(plan);
    require(delayed[2].release == std::vector<std::string>({"b"}), "Kernel input expired before an intervening allocation");
    require(delayed[3].release == std::vector<std::string>({"a", "c"}), "Kernel input did not expire after its actual last read");
}
void unusedGenerationStillExpiresAfterItsEnsure() {
    auto plan = scratch();
    plan.steps = {EnsureBuffer{"a", 1}, EnsureBuffer{"b", 1}};
    const auto schedule = releaseSchedule(plan);
    require(schedule[0].release.empty(), "A generation was released before it existed");
    require(schedule[1].release == std::vector<std::string>({"a"}), "Unused generation was retained until teardown");
}
void unsupportedAndInvalidPlans() {
    auto plan = scratch();
    plan.steps = {FillBuffer{"a", 0, 1, 0}};
    rejects([&] { releaseSchedule(plan); });
    plan.steps = {Branch{1, {}, {}}};
    rejects([&] { releaseSchedule(plan); });
    plan.steps = {Loop{0, {}, 1}};
    rejects([&] { releaseSchedule(plan); });
    plan.steps = {AliasBuffer{"a", "b"}};
    rejects([&] { releaseSchedule(plan); });
    plan.steps = {EnsureBuffer{"undeclared", 1}};
    rejects([&] { releaseSchedule(plan); });
    plan.kernels.push_back({"numeric_kernel", {}});
    ReleaseCursor numeric(plan, true);
    require(!numeric.enabled(), "Numeric plans were incorrectly given Text discard semantics");
}
PlannedQuery groupedPlan() {
    PlannedQuery result;
    result.plan.steps.emplace_back(SetScalar{"text_group_capacity_42", maximum(variable("input") * 2, 1)});
    return result;
}
void boundedBySourceNotCurrentValues() {
    Catalog catalog;
    catalog.pushTableMetadata(TableMetadata("CUSTOMER", {"c_region"}, 300000, false));
    AggregateNode aggregate;
    aggregate.group_by_exprs.push_back(std::make_unique<ColumnRefExpr>("c_region", "CUSTOMER"));
    auto plan = groupedPlan();
    require(boundGroupCapacity(plan, &aggregate, catalog), "Source-row bound was not selected");
    const auto& capacity = std::get<SetScalar>(plan.plan.steps.front().operation).value;
    require(capacity.evaluate({{"input", 49075620}}) == 600000, "Bound still scales with fact rows");
    require(capacity.evaluate({{"input", 3}}) == 6, "Original small-input bound was removed");
    require(capacity.evaluate({{"input", 0}}) == 1, "Empty input has invalid capacity");
    require(!boundGroupCapacity(plan, nullptr, catalog), "No aggregate unexpectedly changed");
    auto ambiguous = groupedPlan();
    ambiguous.plan.steps.push_back(ambiguous.plan.steps.front());
    rejects([&] { boundGroupCapacity(ambiguous, &aggregate, catalog); });
    Catalog huge;
    huge.pushTableMetadata(TableMetadata("CUSTOMER", {"c_region"}, std::numeric_limits<std::uint64_t>::max(), false));
    rejects([&] { boundGroupCapacity(plan, &aggregate, huge); });
}
void choices() {
    require(!releases(parseVariant("original")) && !boundsGroups(parseVariant("original")), "Wrong control");
    require(releases(parseVariant("release")) && !boundsGroups(parseVariant("release")), "Wrong release");
    require(!releases(parseVariant("bound")) && boundsGroups(parseVariant("bound")), "Wrong bound");
    require(releases(parseVariant("combined")) && boundsGroups(parseVariant("combined")), "Wrong combined");
    rejects([] { parseVariant("bad"); });
}
void rowIdsUseOnlyProvenSourceRange() {
    const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1;
    for (const auto variant : {parseVariant("rowids"), parseVariant("rowids-combined")}) {
        for (const auto rows : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{59986217}, limit})
            require(rowIdType(rows, variant) == DB_TYPE_INT32, "Proven source row IDs still occupy 64 bits");
        require(rowIdType(limit + 1, variant) == DB_TYPE_UINT64, "Source row ID does not fit signed Int32");
        require(rowIdType(std::numeric_limits<std::uint64_t>::max(), variant) == DB_TYPE_UINT64,
                "Huge source row count narrowed/wrapped");
    }
    for (const auto variant : {Variant::Original, Variant::Release, Variant::BoundGroups, Variant::Combined})
        require(rowIdType(59986217, variant) == DB_TYPE_UINT64, "Existing control mode changed row-ID width");
    require(!releases(Variant::CompactRows) && !boundsGroups(Variant::CompactRows), "Standalone width also changed lifetime/groups");
    require(releases(Variant::CompactCombined) && boundsGroups(Variant::CompactCombined), "Combined width omitted M1");
}
}
int main() {
    return db::repair::tests::run({choices, referencesKeepOwners, reusedSlotsAreDistinctGenerations,
        kernelAndPrefixReferences, unusedGenerationStillExpiresAfterItsEnsure, unsupportedAndInvalidPlans,
        boundedBySourceNotCurrentValues, rowIdsUseOnlyProvenSourceRange}, "Memory experiment host checks passed");
}
