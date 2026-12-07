#include "page_plan.h"
#include "page_limits.h"
#include "host_fixture.h"
#include "../test_main.h"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <sstream>

namespace {
using namespace db;
using namespace db::repair::rows;
using namespace db::repair::rows::tests;
void check(bool value) { if (!value) throw std::runtime_error("R1 page-plan behavior check failed"); }
void splitKeepsRowsAndMakesBoundedValues() {
    const auto tables = catalog();
    auto sample = example(sql, tables);
    const auto spec = splitProjection(sample.query, *sample.prepared.query.plan, tables);
    check(spec && spec->types.size() == 4 && spec->references.size() == 2);
    check(pageKernel(sample.query.plan) && !isPageExecution(sample.query.plan));
    const auto& page_code = sample.query.bodies.at(*pageKernel(sample.query.plan)).code;
    check(page_code.find(std::string("const auto r=page_r+") + beginScalar + ";") != std::string::npos);
    check(isPageExecution(spec->plan));
    check(std::holds_alternative<PublishResult>(sample.query.plan.steps.back().operation));
    for (const auto& step : sample.query.plan.steps) {
        check(!std::holds_alternative<EnsureColumns>(step.operation));
        if (const auto* ensure = std::get_if<EnsureBuffer>(&step.operation))
            check(std::find(spec->values.begin(), spec->values.end(), ensure->buffer) == spec->values.end());
    }
    auto page = spec->plan;
    setWindow(page, 27, 4, 31);
    check(std::get<SetScalar>(page.steps[0].operation).value.evaluate({}) == 27);
    check(std::get<SetScalar>(page.steps[1].operation).value.evaluate({}) == 4);
    try { setWindow(page, 30, 2, 31); throw std::logic_error("Expected bad window"); }
    catch (const std::out_of_range&) {}
    check(std::get<SetScalar>(page.steps[0].operation).value.evaluate({}) == 27);
}
void valuesDoNotSpecializePage() {
    const auto tables = catalog();
    auto a = example(sql, tables);
    auto b = example("SELECT * FROM lineorder,customer WHERE lo_custkey=c_custkey AND c_region='EUROPE'", tables);
    const auto left = splitProjection(a.query, *a.prepared.query.plan, tables);
    const auto right = splitProjection(b.query, *b.prepared.query.plan, tables);
    check(left && right && left->key == right->key);
}
void unsupportedOutputKeepsOriginal() {
    const auto tables = catalog(true);
    auto sample = example(sql, tables);
    const auto before = describePlan(sample.query.plan);
    check(!splitProjection(sample.query, *sample.prepared.query.plan, tables));
    check(before == describePlan(sample.query.plan));
}
void malformedSourceIsAtomic() {
    const auto tables = catalog();
    auto sample = example(sql, tables);
    for (auto& body : sample.query.bodies)
        if (body.name.rfind("text_projection_", 0) == 0) body.code = "broken source";
    const auto before = describePlan(sample.query.plan);
    try { splitProjection(sample.query, *sample.prepared.query.plan, tables); throw std::logic_error("Expected malformed source rejection"); }
    catch (const std::runtime_error&) {}
    check(before == describePlan(sample.query.plan));
}
template<class Action> void fails(const Action& action) {
    try { action(); } catch (const std::runtime_error&) { return; }
    throw std::logic_error("Expected bounded R1 failure");
}
void boundsAndHostEstimate() {
    check(positiveBudget(nullptr, 91) == 91 && positiveBudget("73", 91) == 73);
    for (const auto* value : {"", "0", "-1", "3bytes", "18446744073709551616"}) fails([&] { positiveBudget(value, 91); });
    std::istringstream input("HugePages_Total: 0\nMemAvailable: 123 kB\n");
    check(availableHostBytes(input) == 123 * 1024);
    std::istringstream missing("Other: 17 kB\n");
    fails([&] { availableHostBytes(missing); });
    std::istringstream wrong("MemAvailable: 5 MB\n");
    fails([&] { availableHostBytes(wrong); });
    PageSpec spec;
    spec.types = {DB_TYPE_INT64, DB_TYPE_TEXT};
    spec.text_widths = {0, 25};
    check(maximumPageRows(spec, 26 * 7) == 7);
    fails([&] { maximumPageRows(spec, 25); });
    check(estimatedHostBytes(spec, 0) == 0 && estimatedHostBytes(spec, 2) > 2 * (16 + sizeof(std::string) + 25));
    fails([&] { estimatedHostBytes(spec, std::numeric_limits<std::uint64_t>::max()); });
}
}
int r1PlanChecks() {
    setenv("CRYSTAL_REPAIR_MEMORY_VARIANT", "rowids-combined", 1);
    return db::repair::tests::run({splitKeepsRowsAndMakesBoundedValues, valuesDoNotSpecializePage,
                                 unsupportedOutputKeepsOriginal, malformedSourceIsAtomic, boundsAndHostEstimate}, "R1 page plan checks passed");
}
#ifndef CRYSTAL_R1_COMBINED_HOST_TESTS
int main() { return r1PlanChecks(); }
#endif
