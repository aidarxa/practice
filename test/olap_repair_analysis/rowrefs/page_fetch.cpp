#include "rowref_state.h"
#include "page_limits.h"
#include "core/pcuda_plan_runtime.h"
#include "core/text_fetch.h"
#include "core/module_contract_v2.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>

namespace db::repair::rows {
namespace detail {
const PageSpec& spec(ExecutionContext&);
Owners& pages(ExecutionContext&);
LoadedKernels kernels(ExecutionContext&);
const ParameterValues& parameters(ExecutionContext&);
FetchStats& stats(ExecutionContext&);
void finish(ExecutionContext&);
}
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
std::uint64_t option(const char* name, std::uint64_t fallback) {
    return positiveBudget(std::getenv(name), fallback);
}
std::uint64_t availableHost() {
    std::ifstream input("/proc/meminfo");
    return availableHostBytes(input);
}
std::uint64_t hostPreflight(const PageSpec& spec, std::uint64_t rows) {
    const auto bytes = estimatedHostBytes(spec, rows);
    if (bytes > SIZE_MAX) throw std::overflow_error("R1 CPU result exceeds size_t");
    const auto budget = std::getenv("CRYSTAL_REPAIR_HOST_BUDGET_BYTES") ?
        option("CRYSTAL_REPAIR_HOST_BUDGET_BYTES", 0) : availableHost();
    if (bytes > budget) throw std::runtime_error("R1 complete CPU result exceeds checked host budget");
    return bytes;
}
void initialize(QueryResult& result, ExecutionContext& context, std::uint64_t copy_rows, std::uint64_t offset) {
    result.has_columnar_result = result.dense_result = true;
    result.row_count = context.result_row_count_;
    result.partial_result = copy_rows != result.row_count;
    result.materialized_row_offset = offset;
    result.materialized_row_count = copy_rows;
    const auto count = result.columns.size();
    result.column_data.resize(count); result.column_i64.resize(count);
    result.column_u64.resize(count); result.column_f64.resize(count);
    result.column_text.resize(count); result.column_validity_bitmap.resize(count);
    for (std::size_t col = 0; col < count; ++col) {
        if (result.columns[col].nullable) throw std::runtime_error("R1 first experiment does not accept nullable output");
        if (result.columns[col].type == LogicalType::Text) result.column_text[col].reserve(copy_rows);
        else {
            result.column_i64[col].reserve(copy_rows);
            result.column_data[col].reserve(copy_rows);
        }
    }
}
std::uint64_t pageRows(const PageSpec& spec) {
    return maximumPageRows(spec, option("CRYSTAL_REPAIR_PAGE_BYTES", 16 * 1024 * 1024));
}
template<class T> std::vector<T> copy(ExecutionContext& context, const std::string& name, std::uint64_t count) {
    const auto bytes = checkedSizeMultiply(count, sizeof(T));
    if (bytes > SIZE_MAX) throw std::overflow_error("R1 transfer exceeds size_t");
    const auto& owner = detail::pages(context).at(name);
    if (bytes > owner->capacity()) throw std::out_of_range("R1 transfer outside page capacity");
    RuntimeAllocation staging(context.runtime_, bytes, MemoryKind::Pinned);
    std::vector<T> result(count);
    context.runtime_->copyAsync(staging.data(), owner->data(), bytes);
    context.runtime_->wait();
    if (bytes) std::memcpy(result.data(), staging.data(), bytes);
    return result;
}
void appendColumn(QueryResult& result, ExecutionContext& context, const PageSpec& spec,
                  std::size_t col, std::uint64_t count) {
    const auto valid = copy<std::uint8_t>(context, spec.validity[col], count);
    if (std::any_of(valid.begin(), valid.end(), [](auto value) { return value != 1; }))
        throw std::runtime_error("R1 nonnullable page has an invalid value");
    if (spec.types[col] == DB_TYPE_TEXT) {
        if (!context.text_fetch_) context.text_fetch_ = std::make_shared<TextFetch>(context.runtime_);
        const auto* views = reinterpret_cast<const TextView*>(detail::pages(context).at(spec.values[col])->data());
        auto values = context.text_fetch_->read(views, nullptr, count, 0, count);
        result.column_text[col].insert(result.column_text[col].end(),
                                       std::make_move_iterator(values.begin()), std::make_move_iterator(values.end()));
    } else {
        const auto values = copy<std::int64_t>(context, spec.values[col], count);
        result.column_i64[col].insert(result.column_i64[col].end(), values.begin(), values.end());
        for (const auto value : values) result.column_data[col].push_back(static_cast<unsigned long long>(value));
    }
}
struct Finish {
    ExecutionContext& context;
    ~Finish() { detail::finish(context); }
};
}
void fetch(QueryResult& result, ExecutionContext& context, const QueryFetchOptions& options) {
    Finish finish{context};
    const auto& spec = detail::spec(context);
    const auto total = context.result_row_count_;
    const auto rows = options.limit_enabled && options.row_limit ? std::min(total, options.row_limit) : total;
    const auto offset = total - rows;
    auto& stats = detail::stats(context);
    stats.used = true;
    stats.cpu_preflight_bytes = hostPreflight(spec, rows);
    initialize(result, context, rows, offset);
    const auto maximum = pageRows(spec);
    auto page = spec.plan;
    const auto loaded = detail::kernels(context);
    for (std::uint64_t done = 0; done < rows;) {
        const auto count = std::min(maximum, rows - done);
        setWindow(page, checkedSizeAdd(offset, done), count, total);
        const auto build_start = Clock::now();
        executePcudaplan(page, detail::parameters(context), loaded, context);
        stats.materialize_ms += elapsed(build_start);
        const auto fetch_start = Clock::now();
        for (std::size_t col = 0; col < spec.types.size(); ++col) appendColumn(result, context, spec, col, count);
        stats.copy_and_append_ms += elapsed(fetch_start);
        stats.pages = checkedSizeAdd(stats.pages, 1);
        stats.largest_page_rows = std::max(stats.largest_page_rows, count);
        done = checkedSizeAdd(done, count);
    }
}
}
