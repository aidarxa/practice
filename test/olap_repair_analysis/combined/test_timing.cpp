/** @file @brief Синтетические значения для проверки JSON, не измерение SQL. */
#include "timing_record.h"
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    db::QueryResult result;
    result.row_count = 12345;
    result.materialized_row_count = 5;
    result.materialized_row_offset = 99;
    auto& t = result.timing;
    t.model = "unit-test\"json";
    t.total_query_ms = 99.5; t.engine_ms = 400;
    t.generated_execute_ms = 11.125; t.host_fetch_ms = 7.25;
    t.sql_to_pcuda_ms = 0.125; t.prepare_ms = 15; t.codegen_ms = 13;
    t.compile_ms = 3.75; t.library_load_ms = 4;
    t.module_build.compile_wall_ms = 1.5; t.module_build.compile_user_ms = 1;
    t.module_build.compile_system_ms = 0.5; t.module_build.link_wall_ms = 2.5;
    t.module_build.link_user_ms = 2; t.module_build.link_system_ms = 0.25;
    t.module_build.build_elapsed_ms = 2;
    t.module_events.plan_codegen = 1; t.module_events.module_codegen = 2;
    t.module_events.compiler = 3; t.module_events.linker = 4;
    t.module_events.loads = 5; t.module_events.symbols = 9007199254740993ULL;
    db::repair::rows::FetchStats page;
    page.pages = 3; page.largest_page_rows = 7; page.cpu_preflight_bytes = 123456;
    page.materialize_ms = 5.75; page.copy_and_append_ms = 6.125;
    db::cli::StartupTimingStats startup;
    startup.startup_ms = 20; startup.data_load_ms = 30; startup.main_to_first_result_ms = 80;
    db::repair::combined::writeTiming(result, startup, page, argv[1]);
}
