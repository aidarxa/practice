#include "full_result_dump.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string_view>

namespace db::repair::memory {
namespace {
namespace fs = std::filesystem;
std::ofstream output(const fs::path& path) {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    return stream;
}
template<class T> void binary(const fs::path& path, const std::vector<T>& values) {
    const auto bytes = checkedSizeMultiply(values.size(), sizeof(T));
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::overflow_error("Export exceeds streamsize");
    auto stream = output(path);
    if (bytes) stream.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(bytes));
}
void text(const fs::path& directory, const std::string& prefix, const std::vector<std::string>& values) {
    auto bytes = output(directory / (prefix + ".bytes"));
    std::vector<std::uint64_t> offsets{0};
    for (const auto& value : values) {
        offsets.push_back(checkedSizeAdd(offsets.back(), value.size()));
        if (value.size() > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()))
            throw std::overflow_error("Text export exceeds streamsize");
        bytes.write(value.data(), static_cast<std::streamsize>(value.size()));
    }
    binary(directory / (prefix + ".offsets"), offsets);
}
void complete(const QueryResult& result) {
    if (!result.has_columnar_result || result.partial_result || result.materialized_row_offset ||
        result.materialized_row_count != result.row_count || result.columns.size() != result.column_names.size())
        throw std::runtime_error("Expected a complete columnar result");
}
std::string identifier(const std::string& name) {
    const auto ascii = [](unsigned char ch) {
        constexpr std::string_view allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
        return allowed.find(ch) != std::string_view::npos;
    };
    if (name.empty() || !std::all_of(name.begin(), name.end(), ascii))
        throw std::runtime_error("Diagnostic export requires plain native column identifiers");
    return name;
}
template<class T> const std::vector<T>& column(const std::vector<std::vector<T>>& values,
                                             std::size_t index, std::size_t rows) {
    if (values.at(index).size() != rows) throw std::runtime_error("Incomplete export column");
    return values.at(index);
}
void dumpColumn(const QueryResult& result, std::size_t index, const fs::path& directory, std::ostream& schema) {
    const auto& descriptor = result.columns[index];
    const auto prefix = "column-" + std::to_string(index);
    if (descriptor.nullable) throw std::runtime_error("This native export requires a separate NULL contract");
    schema << "{\"name\":" << std::quoted(identifier(result.column_names[index]))
           << ",\"prefix\":" << std::quoted(prefix) << ",\"type\":";
    if (descriptor.type == LogicalType::Int64) {
        binary(directory / (prefix + ".i64"), column(result.column_i64, index, result.row_count));
        schema << "\"Int64\"}";
    } else if (descriptor.type == LogicalType::Text) {
        text(directory, prefix, column(result.column_text, index, result.row_count));
        schema << "\"Text\"}";
    } else throw std::runtime_error("Unexpected type in complete native SELECT * export");
}
}
void dumpFullResult(const QueryResult& result, const std::filesystem::path& directory) {
    complete(result);
    if (!std::filesystem::create_directory(directory)) throw std::runtime_error("Export directory must be new");
    auto schema = output(directory / "schema.json");
    schema << "{\"rows\":" << result.row_count << ",\"columns\":[";
    for (std::size_t col = 0; col < result.columns.size(); ++col) {
        if (col) schema << ',';
        dumpColumn(result, col, directory, schema);
    }
    const auto& timing = result.timing;
    schema << "],\"scope\":\"full fetch, diagnostics only\",\"generated_execute_ms\":" << timing.generated_execute_ms
           << ",\"summary_ms\":" << timing.total_query_ms << ",\"host_fetch_ms\":" << timing.host_fetch_ms << "}\n";
}
}
