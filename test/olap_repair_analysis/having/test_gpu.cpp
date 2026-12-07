/** @file
 * @brief Дополнительные поведенческие проверки: нулевая/отрицательная SUM и NULL.
 * @details Малые данные дополняют, но не заменяют полный native SF10. Ожидания
 * заданы независимо от device helpers; проверяются настоящие результаты GPU.
 */
#include "core/execution.h"
#include <algorithm>
#include <iostream>
#include <optional>

namespace {
using Cell = std::optional<std::int64_t>;
using Rows = std::vector<std::vector<Cell>>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

class Fixture {
public:
    explicit Fixture(bool nullable) : config_(db::loadCrystalConfig()),
        catalog_(std::make_shared<Catalog>()), runtime_(std::make_shared<db::DeviceRuntime>(config_)),
        engine_(catalog_, std::make_unique<db::ProcessModuleCache>(),
                std::make_unique<db::AdaptiveCppCompiler>(config_), std::make_unique<db::DynamicLibraryExecutor>()) {
        context_.runtime_ = runtime_;
        context_.config_ = config_;
        context_.result_buffer_ = std::make_unique<db::DynamicDeviceBuffer<unsigned long long>>(runtime_, 0);
        context_.result_validity_buffer_ = std::make_unique<db::DynamicDeviceBuffer<std::uint64_t>>(runtime_, 0);
        TableMetadata table("LINEORDER", {"lo_quantity", "lo_revenue"}, 6, true);
        table.setColumnStats("lo_quantity", {1, 3, 3});
        table.setColumnNullable("lo_revenue", nullable);
        catalog_->pushTableMetadata(std::move(table));
        input("lo_quantity", {1, 1, 2, 2, 3, 3});
        input("lo_revenue", {3, -3, -2, -3, 4, 5});
        if (nullable) {
            auto& validity = context_.base_columns_.at("d_lo_revenue").validity;
            validity = std::make_unique<db::DynamicDeviceBuffer<std::uint64_t>>(runtime_, 1);
            validity->copyFromHost(std::vector<std::uint64_t>{0});
        }
    }

    void expect(const std::string& sql, Rows expected, bool ready = false) {
        std::cout << sql << std::endl;
        engine_.executeQuery(sql, &context_);
        auto actual = rows();
        std::sort(actual.begin(), actual.end());
        std::sort(expected.begin(), expected.end());
        require(actual == expected, "Ответ GPU отличается от независимого ожидания");
        if (ready) {
            const auto& events = context_.timing_.module_events;
            require(events.plan_codegen == 0 && events.module_codegen == 0 && events.compiler == 0 &&
                    events.linker == 0 && events.loads == 0 && events.symbols == 0,
                    "Совместимая смена параметров вызвала подготовку модулей");
        }
    }

private:
    db::CrystalConfig config_;
    std::shared_ptr<Catalog> catalog_;
    std::shared_ptr<db::DeviceRuntime> runtime_;
    db::ExecutionContext context_;
    db::QueryEngine engine_;

    void input(const std::string& name, const std::vector<int>& values) {
        db::LoadedDeviceColumn column;
        column.values = std::make_unique<db::DynamicDeviceBuffer<int>>(runtime_, values.size());
        column.values->copyFromHost(values);
        context_.base_columns_.emplace("d_" + name, std::move(column));
    }

    std::vector<Cell> column(std::size_t index) {
        auto& storage = context_.result_column_storage_.at(index);
        const auto count = context_.result_row_count_;
        std::vector<std::uint64_t> flags;
        storage.validity->copyToHost(flags, (count + 63) / 64);
        std::vector<std::int64_t> signed_values;
        if (storage.type == LogicalType::Int64) storage.i64->copyToHost(signed_values, count);
        else {
            require(storage.type == LogicalType::UInt64, "Неожиданный тип тестового результата");
            std::vector<std::uint64_t> unsigned_values;
            storage.u64->copyToHost(unsigned_values, count);
            for (const auto value : unsigned_values) {
                require(value <= 6, "COUNT тестовых шести строк переполнен");
                signed_values.push_back(static_cast<std::int64_t>(value));
            }
        }
        std::vector<Cell> result(count);
        for (std::size_t row = 0; row < count; ++row)
            if (!context_.result_columns_.at(index).nullable || (flags.at(row / 64) & (1ULL << (row % 64))))
                result[row] = signed_values.at(row);
        return result;
    }

    Rows rows() {
        require(context_.result_is_columnar_, "Ожидается настоящий typed columnar ответ");
        Rows result(context_.result_row_count_, std::vector<Cell>(context_.result_column_count_));
        for (std::size_t c = 0; c < context_.result_column_count_; ++c) {
            const auto values = column(c);
            for (std::size_t row = 0; row < result.size(); ++row) result[row][c] = values[row];
        }
        return result;
    }
};

std::string grouped(const std::string& threshold) {
    return "SELECT lo_quantity,SUM(lo_revenue) FROM lineorder GROUP BY lo_quantity HAVING SUM(lo_revenue)>" + threshold;
}

void nonnull() {
    Fixture fixture(false);
    fixture.expect(grouped("-10"), {{1, 0}, {2, -5}, {3, 9}});
    fixture.expect(grouped("-5"), {{1, 0}, {3, 9}}, true);
    fixture.expect(grouped("0"), {{3, 9}}, true);
    fixture.expect(grouped("9"), {}, true);
    fixture.expect(grouped("NULL"), {}, true);
    fixture.expect(grouped("-10"), {{1, 0}, {2, -5}, {3, 9}}, true);
    const auto filtered = [](int limit) {
        return "SELECT lo_quantity,SUM(lo_revenue) FROM lineorder WHERE lo_quantity>" +
            std::to_string(limit) + " GROUP BY lo_quantity HAVING SUM(lo_revenue)>-10";
    };
    fixture.expect(filtered(10), {});
    fixture.expect(filtered(1), {{2, -5}, {3, 9}}, true);
    fixture.expect("SELECT lo_quantity,SUM(lo_revenue) FROM lineorder GROUP BY lo_quantity HAVING SUM(lo_revenue)=0", {{1, 0}});
}

void missing() {
    Fixture fixture(true);
    fixture.expect(grouped("-10"), {});
    fixture.expect(grouped("NULL"), {}, true);
    fixture.expect("SELECT SUM(lo_revenue),COUNT(lo_revenue),COUNT(*) FROM lineorder", {{std::nullopt, 0, 6}});
    fixture.expect("SELECT SUM(lo_revenue),COUNT(lo_revenue),COUNT(*) FROM lineorder WHERE lo_quantity>10",
                   {{std::nullopt, 0, 0}});
}
}

int main() {
    try {
        nonnull();
        missing();
        std::cout << "Дополнительные GPU-проверки HAVING пройдены.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
