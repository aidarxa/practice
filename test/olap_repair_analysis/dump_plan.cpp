/** @file @brief Host-only Text-plan inspection; no GPU runtime or query execution. */
#include "core/translator.h"
#include "core/optimizer_rules.h"
#include "core/text_plan.h"
#include "core/module_contract_v2.h"
#include "storage/ssb_dataset.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <type_traits>

namespace {
void dump(const db::ExecutionPlan& plan) {
    for (const auto& buffer : plan.buffers)
        std::cout << "buffer\t" << buffer.name << '\t' << buffer.type << '\t'
                  << db::abi2::kernelTypeBytes(buffer.type) << '\t' << static_cast<int>(buffer.role) << '\n';
    for (const auto& step : plan.steps) std::visit([&](const auto& operation) {
        using T = std::decay_t<decltype(operation)>;
        if constexpr (std::is_same_v<T, db::SetScalar>)
            std::cout << "set\t" << operation.name << '\t' << operation.value.describe() << '\n';
        else if constexpr (std::is_same_v<T, db::EnsureBuffer>)
            std::cout << "ensure\t" << operation.buffer << '\t' << operation.elements.describe() << '\n';
        else if constexpr (std::is_same_v<T, db::DevicePrefix>)
            std::cout << "prefix\t" << operation.total << '\t' << operation.elements.describe() << '\n';
        else if constexpr (std::is_same_v<T, db::LaunchKernel>) {
            const auto& kernel = plan.kernels.at(operation.kernel);
            bool text_parameter = false;
            for (const auto& argument : kernel.arguments)
                text_parameter |= argument.schema.kind == DB_ARG_PARAMETER && argument.schema.type == DB_TYPE_TEXT;
            std::cout << "launch\t" << kernel.name << '\t' << operation.grid.describe()
                      << '\t' << text_parameter << '\n';
        }
        else if constexpr (std::is_same_v<T, db::ReadScalar>)
            std::cout << "read\t" << operation.destination << '\n';
        else if constexpr (std::is_same_v<T, db::EnsureColumns>) {
            std::cout << "columns\t" << operation.rows.describe();
            for (const auto type : operation.types) std::cout << '\t' << db::abi2::kernelTypeBytes(type);
            std::cout << '\n';
        } else if constexpr (std::is_same_v<T, db::FillBuffer> || std::is_same_v<T, db::Require> ||
                             std::is_same_v<T, db::PublishResult>) {
            // These have no additional allocation in the inspected straight-line plans.
        } else throw std::runtime_error("diagnostic does not model this physical operation");
    }, step.operation);
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("usage: dump_plan DATA_DIRECTORY SQL_FILE");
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
        if (!input) throw std::runtime_error("cannot open SQL input");
        const std::string sql{std::istreambuf_iterator<char>(input), {}};
        hsql::SQLParserResult parsed;
        hsql::SQLParser::parse(sql, &parsed);
        if (!parsed.isValid() || parsed.size() != 1 || !parsed.getStatement(0)->isType(hsql::kStmtSelect))
            throw std::runtime_error("expected exactly one SELECT");
        auto prepared = db::QueryTranslator{}.prepare(
            static_cast<const hsql::SelectStatement*>(parsed.getStatement(0)), catalog);
        prepared.query.plan = db::Optimizer{}.optimize(std::move(prepared.query.plan));
        if (!db::usesTextPlan(*prepared.query.plan, catalog, prepared.query.parameter_schema))
            throw std::runtime_error("diagnostic is limited to the five nonnullable Text-plan memory cases");
        std::uint64_t text_bytes = 0;
        for (const auto& parameter : prepared.parameters)
            if (parameter.type() == db::ParameterType::Text && !parameter.isNull())
                text_bytes = db::checkedSizeAdd(text_bytes, parameter.asText().size());
        std::cout << "text-parameter-bytes\t" << text_bytes << '\n';
        dump(db::lowerTextPlan(*prepared.query.plan, catalog, prepared.query.parameter_schema).plan);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
