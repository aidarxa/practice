/** @file @brief Полный ответ семи форм; запись файлов строго после CPU-ready. */
#include "db/database_instance.h"
#include "result_dump.h"
#include "timing_record.h"
#include "../positive_uint.h"
#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
    db::cli::StartupTiming startup;
    try {
        if (argc != 4) throw std::runtime_error("usage: repair_set_export SQL_FILE NEW_DIRECTORY REPEATS");
        const auto repeats = db::repair::positiveUnsigned(argv[3], "Invalid repeats");
        if (!std::filesystem::create_directory(argv[2])) throw std::runtime_error("Output directory must be new");
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot read SQL");
        const std::string sql{std::istreambuf_iterator<char>(input), {}};
        db::DatabaseInstance database;
        startup.databaseReady();
        database.loadData();
        startup.dataReady();
        for (std::uint64_t i = 0; i < repeats; ++i) {
            const auto result = database.executeQuery(sql);
            startup.resultReady();
            const auto directory = std::filesystem::path(argv[2]) / std::to_string(i);
            db::repair::combined::dumpComplete(result, directory);
            db::repair::combined::writeTiming(result, startup.stats(), db::repair::rows::lastFetchStats(),
                                             directory / "timing.json");
            std::cout << "Complete CPU result: " << result.row_count << " rows\n";
        }
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
