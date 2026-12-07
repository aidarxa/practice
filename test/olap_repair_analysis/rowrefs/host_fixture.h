#pragma once
/** @file @brief Один SQL-пример для обычных проверок плана и владельцев R1. */
#include "page_plan.h"
#include "core/translator.h"
#include "core/optimizer_rules.h"
#include "core/text_plan.h"

namespace db::repair::rows::tests {
inline Catalog catalog(bool nullable = false) {
    Catalog result;
    TableMetadata customers("CUSTOMER", {"c_custkey", "c_region"}, 17, false);
    customers.setColumnStorage("c_region", {PhysicalEncoding::FixedText, 12});
    customers.setColumnNullable("c_region", nullable);
    result.pushTableMetadata(std::move(customers));
    result.pushTableMetadata(TableMetadata("LINEORDER", {"lo_custkey", "lo_revenue"}, 31, true));
    return result;
}
struct Example { PreparedQuery prepared; PlannedQuery query; };
inline Example example(const std::string& sql, const Catalog& tables) {
    hsql::SQLParserResult parsed;
    hsql::SQLParser::parse(sql, &parsed);
    if (!parsed.isValid()) throw std::runtime_error("Invalid R1 test SQL");
    auto prepared = QueryTranslator{}.prepare(static_cast<const hsql::SelectStatement*>(parsed.getStatement(0)), tables);
    prepared.query.plan = Optimizer{}.optimize(std::move(prepared.query.plan));
    auto query = lowerTextPlan(*prepared.query.plan, tables, prepared.query.parameter_schema);
    return {std::move(prepared), std::move(query)};
}
inline constexpr auto sql = "SELECT * FROM lineorder,customer WHERE lo_custkey=c_custkey AND c_region='ASIA'";
}
