#include "policy.h"
#include "../rowrefs/host_fixture.h"
#include "../test_main.h"
#include "core/visitor.h"
#include <iostream>

namespace {
using namespace db;
using namespace db::repair;
using memory::Variant;
void requireSet(bool value) {
    if (!value) throw std::runtime_error("Combined repair policy check failed");
}
ExecutionPlan direct() {
    ExecutionPlan plan;
    plan.kernels.push_back({"text_control", {}});
    plan.buffers = {{"a", DB_TYPE_UINT64, BufferRole::Scratch, ""},
                    {"b", DB_TYPE_UINT64, BufferRole::Scratch, ""}};
    plan.steps = {EnsureBuffer{"a", 9}, FillBuffer{"a", 0, 9, 0}, EnsureBuffer{"b", 1}};
    return plan;
}
void normalPlanKeepsTheCheckedSchedule() {
    const auto plan = direct();
    requireSet(combined::directTextPlan(plan));
    for (const auto variant : {Variant::Release, Variant::Combined, Variant::CompactCombined}) {
        memory::ReleaseCursor cursor(plan, combined::releaseAllowed(plan, variant));
        requireSet(cursor.enabled() && cursor.beforeEnsure("a").empty());
        requireSet(cursor.beforeEnsure("b") == std::vector<std::string>{"a"});
    }
    for (const auto variant : {Variant::Original, Variant::BoundGroups, Variant::CompactRows})
        requireSet(!combined::releaseAllowed(plan, variant));
}
void checkPreserved(const ExecutionPlan& plan) {
    requireSet(!combined::directTextPlan(plan));
    memory::ReleaseCursor cursor(plan, combined::releaseAllowed(plan, Variant::CompactCombined));
    requireSet(!cursor.enabled() && cursor.beforeEnsure("not-required").empty());
}
void unsupportedPlansKeepOriginalOwnership() {
    auto plan = direct();
    for (const auto& operation : std::vector<PlanStep>{
             Loop{0, {}, 1}, Branch{1, {}, {}}, AliasBuffer{"a", "b"}}) {
        plan = direct();
        plan.steps.push_back(operation);
        checkPreserved(plan);
    }
    plan = direct(); plan.buffers.front().role = BufferRole::Alias; checkPreserved(plan);
    plan = direct(); plan.kernels.front().name = "numeric"; checkPreserved(plan);
    checkPreserved(ExecutionPlan{});
}
void invalidDirectPlanStillFailsClosed() {
    auto plan = direct();
    plan.steps = {EnsureBuffer{"undeclared", 1}};
    try {
        memory::ReleaseCursor cursor(plan, combined::releaseAllowed(plan, Variant::CompactCombined));
    } catch (const std::runtime_error&) { return; }
    throw std::logic_error("Invalid direct plan was silently accepted");
}
void groupBoundDoesNotLeakIntoLoops() {
    Catalog catalog;
    catalog.pushTableMetadata(TableMetadata("CUSTOMER", {"c_region"}, 17, false));
    AggregateNode aggregate;
    aggregate.group_by_exprs.push_back(std::make_unique<ColumnRefExpr>("c_region", "CUSTOMER"));
    for (const auto variant : {Variant::CompactCombined, Variant::CompactRows})
    for (const bool loop : {false, true}) {
        PlannedQuery query;
        query.plan = direct();
        query.plan.steps = {SetScalar{"text_group_capacity_42", maximum(variable("input") * 2, 1)}};
        if (loop) query.plan.steps.emplace_back(Loop{0, {}, 1});
        combined::apply(query, &aggregate, aggregate, catalog, variant);
        const auto& capacity = std::get<SetScalar>(query.plan.steps.front().operation).value;
        requireSet(capacity.evaluate({{"input", 1000}}) == (loop || variant == Variant::CompactRows ? 2000 : 34));
        requireSet(capacity.evaluate({{"input", 3}}) == 6);
    }
}
void rowrefCompositionRemainsValueFree() {
    const auto catalog = rows::tests::catalog();
    auto first = rows::tests::example(rows::tests::sql, catalog);
    auto second = rows::tests::example(
        "SELECT * FROM lineorder,customer WHERE lo_custkey=c_custkey AND c_region='EUROPE'", catalog);
    combined::apply(first.query, nullptr, *first.prepared.query.plan, catalog, Variant::CompactCombined);
    combined::apply(second.query, nullptr, *second.prepared.query.plan, catalog, Variant::CompactCombined);
    const auto a = rows::splitProjection(first.query, *first.prepared.query.plan, catalog);
    const auto b = rows::splitProjection(second.query, *second.prepared.query.plan, catalog);
    requireSet(a && b && a->key == b->key && a->references.size() == 2);
}
void acceptedHavingIsRecordNotInferOrControl() {
    Catalog catalog;
    catalog.pushTableMetadata(TableMetadata("LINEORDER", {"lo_orderdate", "lo_revenue"}, 31, true));
    TableMetadata date("DDATE", {"d_datekey", "d_year"}, 7, false);
    date.setColumnStats("d_datekey", {19920101, 19980101, 7});
    date.setColumnStats("d_year", {1992, 1998, 7});
    date.setColumnPrimaryKey("d_datekey");
    catalog.pushTableMetadata(std::move(date));
    hsql::SQLParserResult parsed;
    hsql::SQLParser::parse("SELECT d_year,SUM(lo_revenue) FROM lineorder,ddate "
        "WHERE lo_orderdate=d_datekey GROUP BY d_year HAVING SUM(lo_revenue)>1000000000000", &parsed);
    requireSet(parsed.isValid());
    auto prepared = QueryTranslator{}.prepare(
        static_cast<const hsql::SelectStatement*>(parsed.getStatement(0)), catalog);
    prepared.query.plan = Optimizer{}.optimize(std::move(prepared.query.plan));
    JITContext context;
    context.parameter_schema = prepared.query.parameter_schema;
    JITOperatorVisitor visitor(context, catalog);
    prepared.query.plan->accept(visitor);
    auto query = visitor.buildPhysicalPlan();
    const auto before = query;
    combined::apply(query, nullptr, *prepared.query.plan, catalog, Variant::CompactCombined);
    std::size_t extended = 0;
    for (std::size_t i = 0; i < query.plan.kernels.size(); ++i)
        if (query.plan.kernels[i].arguments.size() == before.plan.kernels[i].arguments.size() + 1)
            ++extended;
    requireSet(extended == 1); // H1 добавляет запись validity, H2/original — нет.
}
}
int main() {
    return db::repair::tests::run({normalPlanKeepsTheCheckedSchedule, unsupportedPlansKeepOriginalOwnership,
        invalidDirectPlanStillFailsClosed, groupBoundDoesNotLeakIntoLoops, rowrefCompositionRemainsValueFree,
        acceptedHavingIsRecordNotInferOrControl},
        "Combined repair policy checks passed");
}
