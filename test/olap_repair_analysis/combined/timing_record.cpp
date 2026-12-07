#include "timing_record.h"
#include "cli/text_format.h"
#include <fstream>
#include <iomanip>
namespace db::repair::combined {
void writeTiming(const QueryResult& result, const cli::StartupTimingStats& startup,
                 const rows::FetchStats& page, const std::filesystem::path& path) {
    const auto& t = result.timing;
    const auto& b = t.module_build;
    const auto& e = t.module_events;
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "{\"timing_model\":" << cli::quoteText(t.model)
        << ",\"logical_rows\":" << result.row_count << ",\"copied_rows\":" << result.materialized_row_count
        << ",\"offset\":" << result.materialized_row_offset << ",\"summary_ms\":" << t.total_query_ms
        << ",\"execute_ms\":" << t.generated_execute_ms << ",\"fetch_ms\":" << t.host_fetch_ms
        << ",\"sql_to_pcuda_ms\":" << t.sql_to_pcuda_ms << ",\"prepare_ms\":" << t.prepare_ms
        << ",\"codegen_ms\":" << t.codegen_ms << ",\"compile_ms\":" << t.compile_ms
        << ",\"load_ms\":" << t.library_load_ms << ",\"build_elapsed_ms\":" << b.build_elapsed_ms
        << ",\"compile_wall_sum_ms\":" << b.compile_wall_ms << ",\"compile_user_sum_ms\":" << b.compile_user_ms
        << ",\"compile_system_sum_ms\":" << b.compile_system_ms << ",\"link_wall_sum_ms\":" << b.link_wall_ms
        << ",\"link_user_sum_ms\":" << b.link_user_ms << ",\"link_system_sum_ms\":" << b.link_system_ms
        << ",\"page_materialize_ms\":" << page.materialize_ms << ",\"copy_and_append_ms\":" << page.copy_and_append_ms
        << ",\"pages\":" << page.pages << ",\"largest_page_rows\":" << page.largest_page_rows
        << ",\"cpu_preflight_bytes\":" << page.cpu_preflight_bytes
        << ",\"startup_ms\":" << startup.startup_ms << ",\"data_load_ms\":" << startup.data_load_ms
        << ",\"main_to_first_result_ms\":" << startup.main_to_first_result_ms
        << ",\"plan_codegen\":" << e.plan_codegen << ",\"module_codegen\":" << e.module_codegen
        << ",\"compiler\":" << e.compiler << ",\"linker\":" << e.linker
        << ",\"loads\":" << e.loads << ",\"symbols\":" << e.symbols << "}\n";
}
}
