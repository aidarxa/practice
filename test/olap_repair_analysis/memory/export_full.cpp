/** @file @brief Диагностический потребитель прежнего полного CPU-owned fetch.
 * Не LIMIT, не курсор страниц и не новый result-ready контракт.
 * Выгрузка файлов происходит после execute/fetch, вне query summary.
 */
#include "db/database_instance.h"
#include "full_result_dump.h"
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
namespace fs = std::filesystem;
}
int main(int argc, char** argv) {
    try {
        if (argc != 3 || !fs::create_directory(argv[2]))
            throw std::runtime_error("usage: memory_export_full SQL_FILE NEW_OUTPUT_DIRECTORY");
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot read complete SQL");
        const std::string sql{std::istreambuf_iterator<char>(input), {}};
        db::DatabaseInstance database;
        database.loadData();
        for (unsigned repeat = 0; repeat < 2; ++repeat) {
            const auto result = database.executeQuery(sql, db::QueryFetchOptions{});
            db::repair::memory::dumpFullResult(result, fs::path(argv[2]) / std::to_string(repeat));
            std::cout << "Complete CPU-owned export: " << result.row_count << " rows, " << result.columns.size() << " columns\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
