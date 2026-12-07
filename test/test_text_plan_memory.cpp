/** @file @brief Structural memory contracts, independent of GPU helpers and runtime pointers. */
#include "core/text_plan_memory.h"
#include "core/operators.h"
#include "core/physical_planner.h"
#include <iostream>
#include <limits>

namespace {
using namespace db;
using namespace db::text_plan;
void require(bool value) {
    if (!value) throw std::runtime_error("Text plan memory contract mismatch");
}
template<class Action> void rejects(const Action& action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected memory policy rejection");
}
ExecutionPlan direct() {
    ExecutionPlan plan;
    plan.kernels.push_back({"text_reader", {
        {"input", {DB_ARG_BUFFER, DB_TYPE_UINT64, DB_ACCESS_READ, 0}, std::string("a"), ""}}});
    for (const auto* name : {"a", "b", "c"})
        plan.buffers.push_back({name, DB_TYPE_UINT64, BufferRole::Scratch, ""});
    return plan;
}
void referencesKeepOwners() {
    auto plan = direct();
    plan.steps = {EnsureBuffer{"a", 9}, EnsureBuffer{"b", 9}, CopyBuffer{"b", "a", 0, 0, 9},
                  EnsureBuffer{"c", 1}, LaunchKernel{0, 1}, EnsureBuffer{"b", 1}};
    ScratchReleaseCursor cursor(plan);
    require(cursor.enabled() && cursor.beforeEnsure("a").empty());
    rejects([&] { cursor.beforeEnsure("c"); });
    require(cursor.beforeEnsure("b").empty());
    require(cursor.beforeEnsure("c") == std::vector<std::string>{"b"});
    require(cursor.beforeEnsure("b") == std::vector<std::string>({"a", "c"}));
    rejects([&] { cursor.beforeEnsure("b"); });
}
void generationsAndUnusedBuffers() {
    auto plan = direct();
    plan.steps = {EnsureBuffer{"a", 90}, FillBuffer{"a", 0, 90, 0}, EnsureBuffer{"a", 1},
                  FillBuffer{"a", 0, 1, 0}, EnsureBuffer{"b", 1}, EnsureBuffer{"c", 1}};
    ScratchReleaseCursor cursor(plan);
    require(cursor.beforeEnsure("a").empty());
    require(cursor.beforeEnsure("a") == std::vector<std::string>{"a"});
    require(cursor.beforeEnsure("b") == std::vector<std::string>{"a"});
    require(cursor.beforeEnsure("c") == std::vector<std::string>{"b"});
}
void serviceReferences() {
    auto plan = direct();
    for (const auto& operation : std::vector<PlanStep>{
             DevicePrefix{"a", "b", 9, "total"}, HostPrefix{"a", "b", 9, "total"},
             CopyBuffer{"b", "a", 0, 0, 9}}) {
        plan.steps = {EnsureBuffer{"a", 9}, EnsureBuffer{"b", 9}, operation, EnsureBuffer{"c", 1}};
        ScratchReleaseCursor cursor(plan);
        require(cursor.beforeEnsure("a").empty() && cursor.beforeEnsure("b").empty());
        require(cursor.beforeEnsure("c") == std::vector<std::string>({"a", "b"}));
    }
    for (const auto& operation : std::vector<PlanStep>{
             ReadScalar{"total", "a", 0}, HostReduce{HostReduce::Kind::Sum, "a", 0, 9, "total"},
             SelectRadixBucket{"a", "rank", "prefix"}, FillBuffer{"a", 0, 9, 0}}) {
        plan.steps = {EnsureBuffer{"a", 9}, EnsureBuffer{"b", 1}, operation, EnsureBuffer{"c", 1}};
        ScratchReleaseCursor cursor(plan);
        require(cursor.beforeEnsure("a").empty() && cursor.beforeEnsure("b").empty());
        require(cursor.beforeEnsure("c") == std::vector<std::string>({"a", "b"}));
    }
    plan.steps = {EnsureBuffer{"a", 1}, SetScalar{"n", 1}, EnsureColumns{{DB_TYPE_INT64}, 1},
                  PublishResult{1, 1, true, 0}, Require{1, "test"}, Wait{"test"}, EnsureBuffer{"b", 1}};
    ScratchReleaseCursor cursor(plan);
    require(cursor.beforeEnsure("a").empty());
    require(cursor.beforeEnsure("b") == std::vector<std::string>{"a"});
}
void originalOwnershipForControlFlow() {
    for (const auto& operation : std::vector<PlanStep>{
             Loop{0, {}, 1}, Branch{1, {}, {}}, AliasBuffer{"a", "b"}}) {
        auto plan = direct();
        plan.steps.push_back(operation);
        ScratchReleaseCursor cursor(plan);
        require(!cursor.enabled() && cursor.beforeEnsure("unused").empty());
    }
    auto plan = direct();
    plan.buffers.front().role = BufferRole::Alias;
    require(!ScratchReleaseCursor(plan).enabled());
    plan = direct(); plan.kernels.front().name = "numeric";
    require(!ScratchReleaseCursor(plan).enabled());
    require(!ScratchReleaseCursor(ExecutionPlan{}).enabled());
}
void invalidDirectPlans() {
    auto plan = direct();
    for (const auto& operation : std::vector<PlanStep>{
             FillBuffer{"a", 0, 1, 0}, EnsureBuffer{"undeclared", 1}, LaunchKernel{0, 1}}) {
        plan.steps = {operation};
        rejects([&] { ScratchReleaseCursor cursor(plan); });
    }
    plan.steps.clear();
    plan.buffers.push_back(plan.buffers.front());
    rejects([&] { ScratchReleaseCursor cursor(plan); });
}
void rowIdBoundary() {
    const auto limit = static_cast<uint64_t>(INT32_MAX) + 1;
    for (const uint64_t rows : {uint64_t{0}, uint64_t{1}, uint64_t{59986217}, limit})
        require(sourceRowIdType(rows) == DB_TYPE_INT32);
    require(sourceRowIdType(limit + 1) == DB_TYPE_UINT64);
    require(sourceRowIdType(UINT64_MAX) == DB_TYPE_UINT64);
}
PlannedQuery grouped() {
    PlannedQuery value;
    value.plan = direct();
    value.plan.steps = {SetScalar{"text_group_capacity_42", maximum(variable("input") * 2, 1)}};
    return value;
}
void groupCapacityProof() {
    Catalog catalog;
    catalog.pushTableMetadata(TableMetadata("CUSTOMER", {"c_region"}, 17, false));
    AggregateNode aggregate;
    aggregate.group_by_exprs.push_back(std::make_unique<ColumnRefExpr>("c_region", "CUSTOMER"));
    auto bounded = grouped();
    boundGroupCapacity(bounded, aggregate, catalog);
    const auto& capacity = std::get<SetScalar>(bounded.plan.steps.front().operation).value;
    require(capacity.evaluate({{"input", 1000}}) == 34);
    require(capacity.evaluate({{"input", 3}}) == 6);
    require(capacity.evaluate({{"input", 0}}) == 1);
    for (const auto& operation : std::vector<PlanStep>{
             Loop{0, {}, 1}, Branch{1, {}, {}}, AliasBuffer{"a", "b"}}) {
        auto original = grouped();
        original.plan.steps.push_back(operation);
        boundGroupCapacity(original, aggregate, catalog);
        require(std::get<SetScalar>(original.plan.steps.front().operation).value.evaluate({{"input", 1000}}) == 2000);
    }
    auto ambiguous = grouped();
    ambiguous.plan.steps.push_back(ambiguous.plan.steps.front());
    rejects([&] { boundGroupCapacity(ambiguous, aggregate, catalog); });
    Catalog huge;
    huge.pushTableMetadata(TableMetadata("CUSTOMER", {"c_region"}, UINT64_MAX, false));
    rejects([&] { boundGroupCapacity(bounded, aggregate, huge); });
    for (const uint64_t rows : {uint64_t{0}, uint64_t{1}}) {
        Catalog tiny;
        tiny.pushTableMetadata(TableMetadata("CUSTOMER", {"c_region"}, rows, false));
        auto result = grouped();
        boundGroupCapacity(result, aggregate, tiny);
        require(std::get<SetScalar>(result.plan.steps.front().operation).value.evaluate({{"input", 1000}}) ==
                std::max<uint64_t>(rows * 2, 1));
    }
    auto unchanged = grouped();
    aggregate.group_by_exprs.push_back(std::make_unique<ColumnRefExpr>("c_region", "CUSTOMER"));
    boundGroupCapacity(unchanged, aggregate, catalog);
    require(std::get<SetScalar>(unchanged.plan.steps.front().operation).value.evaluate({{"input", 1000}}) == 2000);
    aggregate.group_by_exprs.clear();
    boundGroupCapacity(unchanged, aggregate, catalog);
    aggregate.group_by_exprs.push_back(std::make_unique<LiteralIntExpr>(7));
    boundGroupCapacity(unchanged, aggregate, catalog);
    require(std::get<SetScalar>(unchanged.plan.steps.front().operation).value.evaluate({{"input", 1000}}) == 2000);
    auto no_capacity = grouped();
    no_capacity.plan.steps.clear();
    aggregate.group_by_exprs.clear();
    aggregate.group_by_exprs.push_back(std::make_unique<ColumnRefExpr>("c_region", "CUSTOMER"));
    boundGroupCapacity(no_capacity, aggregate, catalog);
}
}
int main() {
    referencesKeepOwners();
    generationsAndUnusedBuffers();
    serviceReferences();
    originalOwnershipForControlFlow();
    invalidDirectPlans();
    rowIdBoundary();
    groupCapacityProof();
    std::cout << "Text plan memory contracts passed\n";
}
