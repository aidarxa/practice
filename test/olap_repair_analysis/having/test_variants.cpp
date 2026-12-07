/** @file
 * @brief Проверки границ опыта и настоящих сгенерированных модулей без GPU.
 * @details Правильность SQL-ответов отдельно проверяется аппаратными запусками.
 * Эти проверки защищают выбор формы, схему аргументов, неизменность и повторение.
 */
#include "variants.h"
#include "core/module_codegen.h"
#include "core/optimizer_rules.h"
#include "core/translator.h"
#include "core/visitor.h"
#include "../test_main.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using db::repair::HavingVariant;
constexpr auto grouped =
    "SELECT d_year,SUM(lo_revenue) FROM lineorder,ddate "
    "WHERE lo_orderdate=d_datekey GROUP BY d_year HAVING SUM(lo_revenue)>1000000000000";

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Action> void rejects(const Action& action) {
    try { action(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Ожидаемая ошибка не обнаружена");
}

Catalog catalog(bool nullable_value = false, bool nullable_key = false) {
    Catalog result;
    TableMetadata fact("LINEORDER", {"lo_orderdate", "lo_revenue"}, 31, true);
    fact.setColumnNullable("lo_revenue", nullable_value);
    result.pushTableMetadata(std::move(fact));
    TableMetadata date("DDATE", {"d_datekey", "d_year"}, 7, false);
    date.setColumnStats("d_datekey", {19920101, 19980101, 7});
    date.setColumnPrimaryKey("d_datekey");
    date.setColumnStats("d_year", {1992, 1998, 7});
    date.setColumnNullable("d_year", nullable_key);
    result.pushTableMetadata(std::move(date));
    return result;
}

struct Example { db::PreparedQuery prepared; db::PlannedQuery plan; };

Example example(const std::string& sql, const Catalog& tables) {
    hsql::SQLParserResult parsed;
    hsql::SQLParser::parse(sql, &parsed);
    if (!parsed.isValid() || parsed.size() != 1)
        throw std::runtime_error("Неверный SQL проверки: "+sql);
    auto prepared = db::QueryTranslator{}.prepare(
        static_cast<const hsql::SelectStatement*>(parsed.getStatement(0)), tables);
    prepared.query.plan = db::Optimizer{}.optimize(std::move(prepared.query.plan));
    db::JITContext context;
    context.parameter_schema = prepared.query.parameter_schema;
    db::JITOperatorVisitor visitor(context, tables);
    prepared.query.plan->accept(visitor);
    return {std::move(prepared), visitor.buildPhysicalPlan()};
}

std::vector<std::string> modules(const db::PlannedQuery& query) {
    std::vector<std::string> result;
    for (std::size_t i = 0; i < query.bodies.size(); ++i)
        result.push_back(db::generatePcudacode(query.plan.kernels.at(i), query.bodies[i], "having-check").source);
    return result;
}

std::size_t changedModules(const db::PlannedQuery& a, const db::PlannedQuery& b) {
    const auto left = modules(a), right = modules(b);
    require(left.size() == right.size(), "Опыт добавил или удалил модуль");
    std::size_t changed = 0;
    for (std::size_t i = 0; i < left.size(); ++i) changed += left[i] != right[i];
    return changed;
}

void choices() {
    using db::repair::parseHavingVariant;
    require(parseHavingVariant("original") == HavingVariant::Original, "Не выбран исходный код");
    require(parseHavingVariant("record") == HavingVariant::RecordValueFlags, "Не выбрана запись признаков");
    require(parseHavingVariant("infer") == HavingVariant::InferValueFlags, "Не выбран вывод признаков");
    rejects([] { db::repair::parseHavingVariant("unknown"); });
}

void originalAndIndependentCopies() {
    const auto tables = catalog();
    const auto input = example(grouped, tables);
    const auto before = modules(input.plan);
    const auto original = db::repair::withHavingVariant(input.plan, *input.prepared.query.plan,
                                                       tables, HavingVariant::Original);
    require(modules(original) == before, "Контрольный вариант изменил программу");
    for (const auto variant : {HavingVariant::RecordValueFlags, HavingVariant::InferValueFlags}) {
        const auto changed = db::repair::withHavingVariant(input.plan, *input.prepared.query.plan, tables, variant);
        const auto expected = variant == HavingVariant::RecordValueFlags ? 2 : 1;
        require(changedModules(input.plan, changed) == expected, "Изменено неверное число модулей");
        require(modules(input.plan) == before, "Опыт изменил общий исходный план");
        const auto twice = db::repair::withHavingVariant(changed, *input.prepared.query.plan, tables, variant);
        require(modules(twice) == modules(changed), "Повторное применение неустойчиво");
    }
}

void recordedArgument() {
    const auto tables = catalog();
    const auto input = example(grouped, tables);
    const auto changed = db::repair::withHavingVariant(input.plan, *input.prepared.query.plan,
                                                      tables, HavingVariant::RecordValueFlags);
    std::size_t extended = 0;
    for (std::size_t i = 0; i < changed.plan.kernels.size(); ++i) {
        const auto& arguments = changed.plan.kernels[i].arguments;
        if (arguments.size() == input.plan.plan.kernels[i].arguments.size()) continue;
        require(arguments.size() == input.plan.plan.kernels[i].arguments.size()+1, "Изменена лишняя привязка");
        const auto& argument = arguments.back();
        require(argument.name == "d_result_validity", "Нет привязки массива признаков");
        require(argument.schema.kind == DB_ARG_BUFFER && argument.schema.type == DB_TYPE_UINT64,
                "Неверная схема массива признаков");
        ++extended;
    }
    require(extended == 1, "Должна дополняться одна схема аргументов");
}

void unsupportedFormsStayUnchanged() {
    const auto tables = catalog();
    const std::vector<std::string> sql{
        "SELECT SUM(lo_revenue) FROM lineorder",
        "SELECT d_year FROM ddate",
        "SELECT d_year,COUNT(*) FROM ddate GROUP BY d_year HAVING COUNT(*)>0",
        "SELECT d_year,COUNT(d_year) FROM ddate GROUP BY d_year HAVING COUNT(d_year)>0",
        "SELECT d_year,SUM(lo_revenue) FROM lineorder,ddate WHERE lo_orderdate=d_datekey GROUP BY d_year",
        "SELECT d_year,SUM(lo_revenue),COUNT(*) FROM lineorder,ddate WHERE lo_orderdate=d_datekey GROUP BY d_year HAVING SUM(lo_revenue)>0"
    };
    for (const auto& text : sql) {
        const auto input = example(text, tables);
        for (const auto variant : {HavingVariant::RecordValueFlags, HavingVariant::InferValueFlags})
            require(modules(db::repair::withHavingVariant(input.plan, *input.prepared.query.plan, tables, variant)) ==
                    modules(input.plan), "Опыт распространился на другую форму SQL");
    }
}

void nullableInputsStayUnchanged() {
    for (const auto settings : {std::pair<bool,bool>{true,false}, {false,true}}) {
        const auto tables = catalog(settings.first, settings.second);
        const auto input = example(grouped, tables);
        for (const auto variant : {HavingVariant::RecordValueFlags, HavingVariant::InferValueFlags})
            require(modules(db::repair::withHavingVariant(input.plan, *input.prepared.query.plan, tables, variant)) ==
                    modules(input.plan), "NULL ошибочно заменён доказанным значением");
    }
}

void brokenSourceDoesNotModifyOriginal() {
    const auto tables = catalog();
    auto input = example(grouped, tables);
    for (auto& body : input.plan.bodies) {
        const auto at = body.code.find("db::atomicAggregate<std::int64_t,db::AggregateOp::Sum>");
        if (at != std::string::npos) body.code.replace(at, 2, "xx");
    }
    const auto before = modules(input.plan);
    rejects([&] { db::repair::withHavingVariant(input.plan, *input.prepared.query.plan,
                                               tables, HavingVariant::RecordValueFlags); });
    require(modules(input.plan) == before, "Ошибка оставила частично изменённую программу");
}

void brokenBindingsAndAmbiguousSource() {
    const auto tables = catalog();
    const auto input = example(grouped, tables);
    for (const bool erase : {false, true}) {
        auto broken = input.plan;
        auto& buffers = broken.plan.buffers;
        const auto found = std::find_if(buffers.begin(), buffers.end(),
            [](const auto& buffer) { return buffer.name == "d_result_validity"; });
        require(found != buffers.end(), "Нет исходного массива признаков");
        if (erase) buffers.erase(found);
        else found->role = db::BufferRole::Scratch;
        rejects([&] { db::repair::withHavingVariant(broken, *input.prepared.query.plan,
                                                   tables, HavingVariant::RecordValueFlags); });
    }
    auto ambiguous = input.plan;
    for (auto& body : ambiguous.bodies)
        if (body.code.find("local_agg_0[") != std::string::npos) body.code += body.code;
    rejects([&] { db::repair::withHavingVariant(ambiguous, *input.prepared.query.plan,
                                               tables, HavingVariant::RecordValueFlags); });
    rejects([&] { db::repair::withHavingVariant(input.plan, *input.prepared.query.plan,
                                               tables, static_cast<HavingVariant>(99)); });
}

void compatibleValuesKeepModules() {
    const auto tables = catalog();
    const auto first = example(grouped, tables);
    auto sql = std::string(grouped);
    sql.replace(sql.find("1000000000000"), 13, "2");
    const auto second = example(sql, tables);
    for (const auto variant : {HavingVariant::RecordValueFlags, HavingVariant::InferValueFlags})
        require(modules(db::repair::withHavingVariant(first.plan, *first.prepared.query.plan, tables, variant)) ==
                modules(db::repair::withHavingVariant(second.plan, *second.prepared.query.plan, tables, variant)),
                "Обычное значение попало в исходник модуля");
}

void environmentBoundary() {
    const auto tables = catalog();
    const auto input = example(grouped, tables);
    const auto before = modules(input.plan);
    unsetenv("CRYSTAL_REPAIR_VARIANT");
    auto result = input.plan;
    db::repair::applyHavingExperiment(result, *input.prepared.query.plan, tables);
    require(modules(result) == before, "Отсутствующий выбор изменил исходный код");
    for (const auto* name : {"original", "record", "infer", "bad"}) {
        setenv("CRYSTAL_REPAIR_VARIANT", name, 1);
        result = input.plan;
        if (std::string(name) == "bad")
            rejects([&] { db::repair::applyHavingExperiment(result, *input.prepared.query.plan, tables); });
        else {
            db::repair::applyHavingExperiment(result, *input.prepared.query.plan, tables);
            require((modules(result) == before) == (std::string(name) == "original"),
                    "Внешний выбор не применён");
        }
    }
    unsetenv("CRYSTAL_REPAIR_VARIANT");
}
}

int main() {
    return db::repair::tests::run({choices, originalAndIndependentCopies, recordedArgument,
        unsupportedFormsStayUnchanged, nullableInputsStayUnchanged, brokenSourceDoesNotModifyOriginal,
        brokenBindingsAndAmbiguousSource, compatibleValuesKeepModules, environmentBoundary},
        "Проверки отдельных вариантов HAVING пройдены.");
}
