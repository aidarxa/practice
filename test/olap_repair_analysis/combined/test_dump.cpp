#include "result_dump.h"
#include "../test_main.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
namespace {
namespace fs = std::filesystem;
fs::path directory;
void requireDump(bool value) {
    if (!value) throw std::runtime_error("Complete diagnostic dump check failed");
}
template<class T> std::vector<T> read(const fs::path& path) {
    const auto bytes = fs::file_size(path);
    requireDump(bytes % sizeof(T) == 0);
    std::vector<T> values(bytes / sizeof(T));
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(values.data()), bytes);
    requireDump(bool(input));
    return values;
}
db::QueryResult base() {
    db::QueryResult result;
    result.columns = {{LogicalType::Int64, 0, false}, {LogicalType::Text, 0, true}};
    result.column_names = {"profit (value)", "native_text"};
    result.row_count = result.materialized_row_count = 3;
    result.tuple_size = 2;
    result.dense_result = result.has_columnar_result = true;
    result.column_i64 = {{-5, 0, 9}, {}};
    result.column_text = {{}, {"", "a ", u8"Я"}};
    result.column_validity_bitmap = {{}, {5}};
    return result;
}
void typedPayloadAndFlags() {
    const auto path = directory / "typed";
    db::repair::combined::dumpComplete(base(), path);
    requireDump(read<std::int64_t>(path / "column-0.values") == std::vector<std::int64_t>({-5, 0, 9}));
    requireDump(read<std::uint64_t>(path / "column-1.offsets") == std::vector<std::uint64_t>({0, 0, 2, 4}));
    requireDump(read<unsigned char>(path / "column-1.bytes") == std::vector<unsigned char>({'a', ' ', 0xd0, 0xaf}));
    requireDump(read<unsigned char>(path / "column-1.valid") == std::vector<unsigned char>({1, 0, 1}));
    std::ifstream schema(path / "schema.json");
    const std::string text{std::istreambuf_iterator<char>(schema), {}};
    requireDump(text.find("profit (value)") != std::string::npos && text.find("\"rows\":3") != std::string::npos);
}
void legacyDensePayload() {
    auto result = base();
    result.has_columnar_result = false;
    result.columns[1].type = LogicalType::Int64;
    result.data = {static_cast<std::uint64_t>(-5LL), 11, 0, 12, 9, 13};
    result.has_cell_validity = true;
    result.cell_validity_bitmap = {0x37};
    const auto path = directory / "legacy";
    db::repair::combined::dumpComplete(result, path);
    requireDump(read<std::int64_t>(path / "column-0.values") == std::vector<std::int64_t>({-5, 0, 9}));
    requireDump(read<std::int64_t>(path / "column-1.values") == std::vector<std::int64_t>({11, 12, 13}));
    requireDump(read<unsigned char>(path / "column-1.valid") == std::vector<unsigned char>({1, 0, 1}));
}
void emptyPayload() {
    auto result = base();
    result.row_count = result.materialized_row_count = 0;
    result.column_i64[0].clear(); result.column_text[1].clear();
    db::repair::combined::dumpComplete(result, directory / "empty");
    requireDump(fs::file_size(directory / "empty/column-0.values") == 0);
    requireDump(read<std::uint64_t>(directory / "empty/column-1.offsets") == std::vector<std::uint64_t>{0});
}
void chunkBoundaryPayload() {
    auto result = base();
    result.columns = {{LogicalType::Int64, 0, true}};
    result.column_names = {"row"};
    result.has_columnar_result = false;
    result.tuple_size = 1;
    result.row_count = result.materialized_row_count = 65537;
    result.data.resize(result.row_count);
    for (std::size_t row = 0; row < result.row_count; ++row) result.data[row] = row;
    result.cell_validity_bitmap.assign(1025, UINT64_MAX);
    result.cell_validity_bitmap.back() = 0;
    db::repair::combined::dumpComplete(result, directory / "boundary");
    const auto values = read<std::int64_t>(directory / "boundary/column-0.values");
    const auto flags = read<unsigned char>(directory / "boundary/column-0.valid");
    requireDump(values.size() == 65537 && values.back() == 65536 && flags.size() == 65537 &&
                flags.front() == 1 && flags.back() == 0);
}
template<class Action> void refused(const Action& action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::logic_error("Invalid full diagnostic response was accepted");
}
void incompleteAnswersAreRejected() {
    auto result = base();
    result.partial_result = true;
    refused([&] { db::repair::combined::dumpComplete(result, directory / "partial"); });
    requireDump(!fs::exists(directory / "partial"));
    result = base(); result.column_i64[0].pop_back();
    refused([&] { db::repair::combined::dumpComplete(result, directory / "short-int"); });
    result = base(); result.column_text[1].pop_back();
    refused([&] { db::repair::combined::dumpComplete(result, directory / "short-text"); });
    result = base(); result.has_columnar_result = false;
    refused([&] { db::repair::combined::dumpComplete(result, directory / "short-legacy"); });
    result = base(); result.materialized_row_count = 2;
    refused([&] { db::repair::combined::dumpComplete(result, directory / "wrong-count"); });
    result = base(); result.materialized_row_offset = 1;
    refused([&] { db::repair::combined::dumpComplete(result, directory / "wrong-offset"); });
    result = base(); result.columns[0].type = LogicalType::Float64;
    refused([&] { db::repair::combined::dumpComplete(result, directory / "unsupported"); });
    refused([&] { db::repair::combined::dumpComplete(base(), directory / "typed"); });
}
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    auto pattern = (fs::path(argv[1]) / "dump-checks-XXXXXX").string();
    const auto* path = mkdtemp(pattern.data());
    if (!path) return 2;
    directory = path;
    std::cout << "Dump check artifacts: " << path << '\n';
    return db::repair::tests::run({typedPayloadAndFlags, legacyDensePayload, emptyPayload, chunkBoundaryPayload,
                                 incompleteAnswersAreRejected}, "Complete dump checks passed");
}
