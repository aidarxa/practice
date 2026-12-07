/** @file @brief Прежний DatabaseInstance/QueryResult, но отдельные R1-копии кода.
 * Файлы результата записываются только после готовности CPU-ответа.
 */
#include "db/database_instance.h"
#include "rowref_state.h"
#include "../memory/full_result_dump.h"
#include "cli/text_format.h"
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
namespace fs = std::filesystem;
void window(const db::QueryResult& result, const fs::path& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "{\"logical_rows\":" << result.row_count << ",\"offset\":" << result.materialized_row_offset
        << ",\"materialized_rows\":" << result.materialized_row_count << ",\"columns\":[";
    for (std::size_t col = 0; col < result.column_names.size(); ++col)
        out << (col ? "," : "") << db::cli::quoteText(result.column_names[col]);
    out << "],\"rows\":[";
    for (std::size_t row = 0; row < result.materialized_row_count; ++row) {
        out << (row ? ",[" : "[");
        for (std::size_t col = 0; col < result.columns.size(); ++col) {
            if (col) out << ',';
            if (result.columns[col].type == LogicalType::Text) out << db::cli::quoteText(result.column_text.at(col).at(row));
            else out << result.column_i64.at(col).at(row);
        }
        out << ']';
    }
    out << "]}\n";
}
void record(const db::QueryResult& result, const fs::path& directory) {
    const auto stats = db::repair::rows::lastFetchStats();
    const auto& timing = result.timing;
    std::ofstream out(directory / "timing.json");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "{\"timing_model\":\"" << (stats.used ? "repair-rowrefs-v1" : "pcuda-modules-v1")
        << "\",\"logical_rows\":" << result.row_count << ",\"materialized_rows\":" << result.materialized_row_count
        << ",\"offset\":" << result.materialized_row_offset << ",\"summary_ms\":" << timing.total_query_ms
        << ",\"reference_execute_ms\":" << timing.generated_execute_ms << ",\"fetch_including_gpu_ms\":" << timing.host_fetch_ms
        << ",\"page_materialize_ms\":" << stats.materialize_ms << ",\"copy_and_append_ms\":" << stats.copy_and_append_ms
        << ",\"pages\":" << stats.pages << ",\"largest_page_rows\":" << stats.largest_page_rows
        << ",\"cpu_preflight_bytes\":" << stats.cpu_preflight_bytes
        << ",\"plan_codegen\":" << timing.module_events.plan_codegen << ",\"module_codegen\":" << timing.module_events.module_codegen
        << ",\"compiler\":" << timing.module_events.compiler << ",\"linker\":" << timing.module_events.linker
        << ",\"loads\":" << timing.module_events.loads << ",\"symbols\":" << timing.module_events.symbols << "}\n";
}
}
int main(int argc, char** argv) {
    try {
        if (argc != 4 || !fs::create_directory(argv[2]))
            throw std::runtime_error("usage: rowrefs_query SQL_FILE NEW_DIRECTORY full|window");
        const bool full = std::string(argv[3]) == "full";
        if (!full && std::string(argv[3]) != "window") throw std::runtime_error("Unknown fetch selection");
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot read SQL");
        const std::string sql{std::istreambuf_iterator<char>(input), {}};
        db::DatabaseInstance database;
        database.loadData();
        db::QueryFetchOptions options;
        options.limit_enabled = !full;
        options.row_limit = 1000;
        for (unsigned repeat = 0; repeat < 2; ++repeat) {
            const auto directory = fs::path(argv[2]) / std::to_string(repeat);
            fs::create_directory(directory);
            const auto result = database.executeQuery(sql, options);
            record(result, directory);
            if (full) db::repair::memory::dumpFullResult(result, directory / "full");
            else window(result, directory / "window.json");
            std::cout << "CPU result: " << result.row_count << " logical rows, " << result.materialized_row_count << " copied rows\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
