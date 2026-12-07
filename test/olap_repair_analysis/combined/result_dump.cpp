#include "result_dump.h"
#include "cli/text_format.h"
#include <algorithm>
#include <fstream>
#include <limits>

namespace db::repair::combined {
namespace {
namespace fs = std::filesystem;
std::ofstream output(const fs::path& path) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    return out;
}
void write(std::ostream& out, const void* values, std::uint64_t bytes) {
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::overflow_error("Diagnostic result exceeds streamsize");
    if (bytes) out.write(static_cast<const char*>(values), static_cast<std::streamsize>(bytes));
}
void validateShape(const QueryResult& result) {
    if (!result.dense_result || result.partial_result || result.materialized_row_offset ||
        result.materialized_row_count != result.row_count ||
        result.columns.size() != result.column_names.size() || result.columns.empty())
        throw std::runtime_error("Expected a complete dense CPU result");
}
void validateComplete(const QueryResult& result) {
    validateShape(result);
    const auto values = checkedSizeMultiply(result.row_count, result.columns.size());
    if (!result.has_columnar_result && (result.tuple_size != result.columns.size() || result.data.size() < values))
        throw std::runtime_error("Incomplete dense row-wise result");
}
void integer(const QueryResult& result, std::size_t column, const fs::path& path) {
    auto out = output(path);
    if (result.has_columnar_result) {
        const auto& values = result.column_i64.at(column);
        if (values.size() != result.row_count) throw std::runtime_error("Incomplete Int64 column");
        write(out, values.data(), checkedSizeMultiply(values.size(), 8));
        return;
    }
    std::vector<std::uint64_t> block(std::min<std::size_t>(result.row_count, 65536));
    for (std::size_t begin = 0; begin < result.row_count;) {
        const auto count = std::min(block.size(), result.row_count - begin);
        for (std::size_t i = 0; i < count; ++i)
            block[i] = result.data[(begin + i) * result.tuple_size + column];
        write(out, block.data(), checkedSizeMultiply(count, 8));
        begin += count;
    }
}
void text(const QueryResult& result, std::size_t column, const fs::path& directory, const std::string& prefix) {
    if (!result.has_columnar_result) throw std::runtime_error("Text cannot use legacy numeric storage");
    const auto& values = result.column_text.at(column);
    if (values.size() != result.row_count) throw std::runtime_error("Incomplete Text column");
    auto bytes = output(directory / (prefix + ".bytes"));
    std::vector<std::uint64_t> offsets{0};
    for (const auto& value : values) {
        offsets.push_back(checkedSizeAdd(offsets.back(), value.size()));
        write(bytes, value.data(), value.size());
    }
    auto out = output(directory / (prefix + ".offsets"));
    write(out, offsets.data(), checkedSizeMultiply(offsets.size(), 8));
}
bool valid(const QueryResult& result, std::size_t row, std::size_t column) {
    const auto& bitmap = result.has_columnar_result ?
        result.column_validity_bitmap.at(column) : result.cell_validity_bitmap;
    const auto bit = result.has_columnar_result ? row : row * result.tuple_size + column;
    return (bitmap.at(bit / 64) >> (bit % 64)) & 1;
}
void flags(const QueryResult& result, std::size_t column, const fs::path& path) {
    auto out = output(path);
    std::vector<std::uint8_t> block(std::min<std::size_t>(result.row_count, 65536));
    for (std::size_t begin = 0; begin < result.row_count;) {
        const auto count = std::min(block.size(), result.row_count - begin);
        for (std::size_t i = 0; i < count; ++i) block[i] = valid(result, begin + i, column);
        write(out, block.data(), count);
        begin += count;
    }
}
void column(const QueryResult& result, std::size_t index, const fs::path& directory, std::ostream& schema) {
    const auto prefix = "column-" + std::to_string(index);
    const auto& descriptor = result.columns[index];
    if (descriptor.type == LogicalType::Int64) integer(result, index, directory / (prefix + ".values"));
    else if (descriptor.type == LogicalType::Text) text(result, index, directory, prefix);
    else throw std::runtime_error("This diagnostic export accepts only Int64/Text");
    if (descriptor.nullable) flags(result, index, directory / (prefix + ".valid"));
    schema << "{\"name\":" << cli::quoteText(result.column_names[index])
        << ",\"prefix\":\"" << prefix << "\",\"type\":\""
        << (descriptor.type == LogicalType::Text ? "Text" : "Int64")
        << "\",\"nullable\":" << (descriptor.nullable ? "true" : "false") << '}';
}
}
void dumpComplete(const QueryResult& result, const fs::path& directory) {
    validateComplete(result);
    if (!fs::create_directory(directory)) throw std::runtime_error("Diagnostic output directory must be new");
    auto schema = output(directory / "schema.json");
    schema << "{\"format\":\"repair-full-dump-v1\",\"rows\":" << result.row_count << ",\"columns\":[";
    for (std::size_t index = 0; index < result.columns.size(); ++index) {
        if (index) schema << ',';
        column(result, index, directory, schema);
    }
    schema << "]}\n";
}
}
