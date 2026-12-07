/** @file @brief Только интервалы CPU-ready; oracle и полная выгрузка отдельными запусками. */
#include "db/database_instance.h"
#include "cli/startup_timing.h"
#include "timing_record.h"
#include "../rowrefs/rowref_state.h"
#include "../positive_uint.h"
#include <fstream>
#include <iostream>
namespace {
void readyRepeat(const db::QueryResult& result) {
    const auto& e = result.timing.module_events;
    if (e.plan_codegen || e.module_codegen || e.compiler || e.linker || e.loads || e.symbols)
        throw std::runtime_error("An immediate benchmark repeat rebuilt/reloaded modules");
}
}
int main(int argc, char** argv) {
    db::cli::StartupTiming startup;
    try {
        if (argc != 5) throw std::runtime_error("usage: repair_set_bench SQL_FILE NEW_DIRECTORY window|full REPEATS");
        const auto repeats = db::repair::positiveUnsigned(argv[4], "Invalid repeats");
        if (!std::filesystem::create_directory(argv[2])) throw std::runtime_error("Output directory must be new");
        const std::string mode(argv[3]);
        if (mode != "window" && mode != "full") throw std::runtime_error("Invalid fetch mode");
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot read SQL");
        const std::string sql{std::istreambuf_iterator<char>(input), {}};
        db::DatabaseInstance database;
        startup.databaseReady();
        database.loadData();
        startup.dataReady();
        db::QueryFetchOptions options;
        options.limit_enabled = mode == "window";
        options.row_limit = 1000;
        for (std::uint64_t i = 0; i < repeats; ++i) {
            const auto result = database.executeQuery(sql, options);
            startup.resultReady();
            if (i) readyRepeat(result);
            db::repair::combined::writeTiming(result, startup.stats(), db::repair::rows::lastFetchStats(),
                std::filesystem::path(argv[2]) / (std::to_string(i) + ".json"));
        }
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
