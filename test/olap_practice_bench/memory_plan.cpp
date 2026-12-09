/** @file Host-only allocation-plan inspection: no GPU runtime or query launch. */
#include "core/translator.h"
#include "core/optimizer_rules.h"
#include "core/text_plan.h"
#include "core/text_plan_memory.h"
#include "core/module_contract_v2.h"
#include "storage/ssb_dataset.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <type_traits>

namespace {
void dump(const db::ExecutionPlan& plan) {
    db::text_plan::ScratchReleaseCursor lifetime(plan);
    if (!lifetime.enabled()) throw std::runtime_error("Expected a direct Text plan");
    for (const auto& buffer : plan.buffers)
        std::cout << "buffer\t" << buffer.name << '\t' << buffer.type << '\t'
                  << db::abi2::kernelTypeBytes(buffer.type) << '\n';
    for (const auto& step : plan.steps) std::visit([&](const auto& op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, db::SetScalar>)
            std::cout << "set\t" << op.name << '\t' << op.value.describe() << '\n';
        else if constexpr (std::is_same_v<T, db::EnsureBuffer>) {
            for (const auto& name : lifetime.beforeEnsure(op.buffer))
                std::cout << "release\t" << name << '\n';
            std::cout << "ensure\t" << op.buffer << '\t' << op.elements.describe() << '\n';
        } else if constexpr (std::is_same_v<T, db::DevicePrefix>)
            std::cout << "prefix\t" << op.total << '\t' << op.elements.describe() << '\n';
        else if constexpr (std::is_same_v<T, db::LaunchKernel>) {
            const auto& kernel = plan.kernels.at(op.kernel);
            bool text_parameter = false;
            for (const auto& argument : kernel.arguments)
                text_parameter |= argument.schema.kind == DB_ARG_PARAMETER && argument.schema.type == DB_TYPE_TEXT;
            std::cout << "launch\t" << kernel.name << '\t' << text_parameter << '\n';
        } else if constexpr (std::is_same_v<T, db::EnsureColumns>) {
            std::cout << "columns\t" << op.rows.describe();
            for (const auto type : op.types) std::cout << '\t' << db::abi2::kernelTypeBytes(type);
            std::cout << '\n';
        } else if constexpr (std::is_same_v<T, db::FillBuffer> || std::is_same_v<T, db::Require> ||
                             std::is_same_v<T, db::PublishResult>) {
            // These direct-plan steps have no allocations.
        } else throw std::runtime_error("Unsupported operation in this allocation calculation");
    }, step.operation);
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("usage: memory_plan DATASET SQL_FILE");
        const auto dataset = db::SsbDataset::open(argv[1]);
        Catalog catalog;
        for (const auto& definition : db::ssbTables) {
            TableMetadata table(definition.name, db::ssbColumnNames(definition.name),
                                dataset.rowCount(definition.name), !*definition.primary_key);
            for (const auto& column : table.getColumnNames())
                table.setColumnStorage(column, db::ssbColumn(column).storage);
            if (*definition.primary_key) table.setColumnPrimaryKey(definition.primary_key);
            catalog.pushTableMetadata(std::move(table));
        }
        std::ifstream input(argv[2]);
        if (!input) throw std::runtime_error("Cannot open SQL");
        const std::string sql{std::istreambuf_iterator<char>(input), {}};
        hsql::SQLParserResult parsed;
        hsql::SQLParser::parse(sql, &parsed);
        if (!parsed.isValid() || parsed.size() != 1 || !parsed.getStatement(0)->isType(hsql::kStmtSelect))
            throw std::runtime_error("Expected one SELECT");
        auto prepared = db::QueryTranslator{}.prepare(
            static_cast<const hsql::SelectStatement*>(parsed.getStatement(0)), catalog);
        prepared.query.plan = db::Optimizer{}.optimize(std::move(prepared.query.plan));
        std::uint64_t bytes = 0;
        for (const auto& parameter : prepared.parameters)
            if (parameter.type() == db::ParameterType::Text && !parameter.isNull())
                bytes = db::checkedSizeAdd(bytes, parameter.asText().size());
        std::cout << "text-parameter-bytes\t" << bytes << '\n';
        dump(db::lowerTextPlan(*prepared.query.plan, catalog, prepared.query.parameter_schema).plan);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
