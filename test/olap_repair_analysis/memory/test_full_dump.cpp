#include "full_result_dump.h"
#include <cstring>
#include <fstream>
#include <iostream>

namespace {
namespace fs = std::filesystem;
void check(bool value) {
    if (!value) throw std::runtime_error("Complete result dump check failed");
}
template<class Action> void rejected(const Action& action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Incomplete/unsafe complete dump was accepted");
}
std::string read(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Missing export file");
    return {std::istreambuf_iterator<char>(input), {}};
}
template<class T> std::vector<T> numbers(const fs::path& path) {
    const auto raw = read(path);
    check(raw.size() % sizeof(T) == 0);
    std::vector<T> values(raw.size() / sizeof(T));
    std::memcpy(values.data(), raw.data(), raw.size());
    return values;
}
db::QueryResult result() {
    db::QueryResult value;
    value.has_columnar_result = true;
    value.row_count = value.materialized_row_count = 3;
    value.columns.resize(2);
    value.columns[0].type = LogicalType::Int64;
    value.columns[1].type = LogicalType::Text;
    value.column_names = {"lo_revenue", "c_name"};
    value.column_i64 = {{-5, 0, 9}, {}};
    value.column_text = {{}, {"a ", "", u8"🙂"}};
    return value;
}
void run(const fs::path& root) {
    auto value = result();
    const auto good = root / "good";
    db::repair::memory::dumpFullResult(value, good);
    check(numbers<std::int64_t>(good / "column-0.i64") == std::vector<std::int64_t>({-5, 0, 9}));
    check(numbers<std::uint64_t>(good / "column-1.offsets") == std::vector<std::uint64_t>({0, 2, 2, 6}));
    check(read(good / "column-1.bytes") == u8"a 🙂");
    check(read(good / "schema.json").find("\"rows\":3") != std::string::npos);
    rejected([&] { db::repair::memory::dumpFullResult(value, good); });
    const auto bad = root / "bad";
    value.partial_result = true;
    rejected([&] { db::repair::memory::dumpFullResult(value, bad); });
    check(!fs::exists(bad));
    value = result();
    value.materialized_row_count = 2;
    rejected([&] { db::repair::memory::dumpFullResult(value, bad); });
    value = result();
    value.has_columnar_result = false;
    rejected([&] { db::repair::memory::dumpFullResult(value, bad); });
    value = result();
    value.materialized_row_offset = 1;
    rejected([&] { db::repair::memory::dumpFullResult(value, bad); });
    value = result();
    value.column_names.pop_back();
    rejected([&] { db::repair::memory::dumpFullResult(value, bad); });
    value = result();
    value.column_i64[0].pop_back();
    rejected([&] { db::repair::memory::dumpFullResult(value, root / "short"); });
    value = result();
    value.columns[1].nullable = true;
    rejected([&] { db::repair::memory::dumpFullResult(value, root / "null"); });
    value = result();
    value.columns[0].type = LogicalType::UInt64;
    rejected([&] { db::repair::memory::dumpFullResult(value, root / "type"); });
    value = result();
    value.column_names[0] = "not\nplain";
    rejected([&] { db::repair::memory::dumpFullResult(value, root / "name"); });
    value = result();
    value.column_names[0] = "";
    rejected([&] { db::repair::memory::dumpFullResult(value, root / "empty-name"); });
    value = result();
    value.row_count = value.materialized_row_count = 0;
    value.column_i64[0].clear();
    value.column_text[1].clear();
    db::repair::memory::dumpFullResult(value, root / "empty");
    check(fs::file_size(root / "empty/column-0.i64") == 0);
    check(numbers<std::uint64_t>(root / "empty/column-1.offsets") == std::vector<std::uint64_t>({0}));
}
}
int main(int argc, char** argv) {
    try {
        check(argc == 2 && fs::create_directory(argv[1]));
        run(argv[1]);
        std::cout << "Complete result dump checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
