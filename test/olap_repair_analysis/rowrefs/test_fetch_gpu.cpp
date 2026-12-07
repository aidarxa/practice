/** @file @brief Контракты R1 на полном native SF10, не измеритель скорости.
 * Число 11916634 уже независимо получено из физических исходных файлов.
 * Содержимое полного ответа проверяется отдельным CPU-разбором, не этим тестом.
 */
#include "db/database_instance.h"
#include "rowref_state.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>

namespace {
using namespace db;
using namespace db::repair::rows;
void requireFetch(bool value) {
    if (!value) throw std::runtime_error("R1 real fetch contract failed");
}
void noModuleWork(const QueryResult& result) {
    const auto& events = result.timing.module_events;
    requireFetch(!events.plan_codegen && !events.module_codegen && !events.compiler &&
                 !events.linker && !events.loads && !events.symbols);
}
std::string region(const std::string& sql, const std::string& value) {
    auto copy = sql;
    const auto at = copy.find("'AMERICA'");
    if (at == std::string::npos || copy.find("'AMERICA'", at + 1) != std::string::npos)
        throw std::runtime_error("Expected the original CUSTOMER/AMERICA SQL");
    copy.replace(at, 9, value);
    return copy;
}
void boundedFailure(DatabaseInstance& database, const std::string& sql, const QueryFetchOptions& options,
                    const char* budget, const std::string& message) {
    setenv(budget, "1", 1);
    bool rejected = false;
    try { database.executeQuery(sql, options); }
    catch (const std::runtime_error& error) { rejected = std::string(error.what()).find(message) != std::string::npos; }
    unsetenv(budget);
    requireFetch(rejected);
    const auto retry = database.executeQuery(sql, options);
    requireFetch(retry.row_count == 11916634 && retry.materialized_row_count == options.row_limit);
    noModuleWork(retry);
}
void check(DatabaseInstance& database, const std::string& sql) {
    QueryFetchOptions options;
    options.limit_enabled = true;
    options.row_limit = 1000;
    const auto first = database.executeQuery(sql, options);
    requireFetch(first.row_count == 11916634 && first.materialized_row_count == 1000 &&
                 first.partial_result && std::string_view(first.timing.model) == "repair-rowrefs-v1");
    const auto saved_i64 = first.column_i64;
    const auto saved_text = first.column_text;
    setenv("CRYSTAL_REPAIR_PAGE_BYTES", "19008", 1); // 64 × (272 value + 25 validity) bytes
    for (const auto count : {1U, 31U, 32U, 63U, 64U, 65U, 257U, 1000U, 1001U}) {
        options.row_limit = count;
        const auto result = database.executeQuery(sql, options);
        const auto stats = lastFetchStats();
        requireFetch(result.row_count == 11916634 && result.materialized_row_count == count &&
                     result.materialized_row_offset == result.row_count - count);
        requireFetch(stats.used && stats.pages == (count + 63) / 64 &&
                     stats.largest_page_rows == std::min(count, 64U));
        noModuleWork(result);
    }
    options.row_limit = 1000;
    for (const auto& value : {"'NOWHERE'", "NULL"}) {
        const auto empty = database.executeQuery(region(sql, value), options);
        requireFetch(empty.row_count == 0 && empty.materialized_row_count == 0 &&
                     lastFetchStats().used && lastFetchStats().pages == 0);
        noModuleWork(empty);
    }
    const auto changed = database.executeQuery(region(sql, "'ASIA'"), options);
    requireFetch(changed.row_count > 1000 && changed.materialized_row_count == 1000);
    noModuleWork(changed);
    boundedFailure(database, sql, options, "CRYSTAL_REPAIR_HOST_BUDGET_BYTES", "host budget");
    boundedFailure(database, sql, options, "CRYSTAL_REPAIR_PAGE_BYTES", "one value row");
    const auto count = database.executeQuery("SELECT COUNT(*) FROM lineorder");
    requireFetch(!lastFetchStats().used && count.row_count == 1);
    const auto back = database.executeQuery(sql, options);
    requireFetch(back.row_count == 11916634 && back.materialized_row_count == 1000);
    noModuleWork(back);
    requireFetch(first.column_i64 == saved_i64 && first.column_text == saved_text);
    std::cout << "R1: 17 successful answers, 2 expected fetch refusals; "
                 "15 repeats/transitions without module work; saved CPU result unchanged\n";
}
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: rowrefs_fetch_checks ORIGINAL_CUSTOMER_AMERICA_SQL");
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot read original SQL");
        const std::string sql{std::istreambuf_iterator<char>(input), {}};
        DatabaseInstance database;
        database.loadData();
        check(database, sql);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
