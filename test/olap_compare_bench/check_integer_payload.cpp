// Offline CPU oracle for the three full, nonnullable integer projections.
// No SQL engine, project storage helpers, GPU runtime, sorting or hashes.
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Column = std::vector<std::int32_t>;
constexpr std::uint64_t max_working_bytes = 4ULL * 1024 * 1024 * 1024;

Column column(const std::filesystem::path& path) {
    const auto bytes = std::filesystem::file_size(path);
    if (bytes % 4 || bytes / 4 >= std::numeric_limits<std::uint32_t>::max() ||
        bytes > max_working_bytes || bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("Unsupported or incomplete source column");
    const std::uint16_t endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1 || sizeof(std::int32_t) != 4)
        throw std::runtime_error("This native-file checker requires a little-endian Int32 host");
    Column result(static_cast<std::size_t>(bytes / 4));
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("Source column read failed");
    return result;
}

std::int64_t integer(std::string_view value) {
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
        value = value.substr(1, value.size() - 2);
    std::int64_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
        throw std::runtime_error("Invalid exact integer in native answer");
    return result;
}

void strip_record_ending(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
}

std::vector<std::uint32_t> counts(std::uint64_t size) {
    if (!size || size > max_working_bytes / sizeof(std::uint32_t) ||
        size > std::vector<std::uint32_t>().max_size())
        throw std::runtime_error("Dense oracle index would exceed its explicit memory bound");
    return std::vector<std::uint32_t>(static_cast<std::size_t>(size), 0);
}

class Histogram {
public:
    explicit Histogram(const Column& first, const Column* second = nullptr) {
        if (first.empty() || (second && first.size() != second->size()))
            throw std::runtime_error("Source row counts differ");
        auto value = [&](std::size_t row) {
            return std::int64_t(first[row]) - (second ? std::int64_t((*second)[row]) : 0);
        };
        low_ = high_ = value(0);
        for (std::size_t row = 1; row < first.size(); ++row) {
            low_ = std::min(low_, value(row));
            high_ = std::max(high_, value(row));
        }
        bins_ = counts(static_cast<std::uint64_t>(high_ - low_) + 1);
        for (std::size_t row = 0; row < first.size(); ++row) {
            auto& count = bins_[static_cast<std::size_t>(value(row) - low_)];
            if (count == std::numeric_limits<std::uint32_t>::max())
                throw std::runtime_error("Histogram count overflow");
            ++count;
        }
    }

    void consume(std::int64_t value) {
        if (value < low_ || value > high_)
            throw std::runtime_error("Answer integer is outside the complete source multiset");
        auto& remaining = bins_[static_cast<std::size_t>(value - low_)];
        if (!remaining) throw std::runtime_error("Answer integer has an extra duplicate or wrong value");
        --remaining;
    }
private:
    std::int64_t low_ = 0, high_ = 0;
    std::vector<std::uint32_t> bins_;
};

class Pairs {
public:
    Pairs(const Column& keys, const Column& revenue) : keys_(keys), revenue_(revenue), used_(keys.size(), 0) {
        if (keys.empty() || keys.size() != revenue.size() || keys.front() < 0 ||
            !std::is_sorted(keys.begin(), keys.end()))
            throw std::runtime_error("Pair checker requires the generated sorted nonnegative source keys");
        first_ = counts(static_cast<std::uint64_t>(keys.back()) + 1);
        std::fill(first_.begin(), first_.end(), static_cast<std::uint32_t>(keys.size()));
        std::size_t group = 0;
        for (std::size_t row = 0; row < keys.size(); ++row) {
            if (!row || keys[row] != keys[row - 1]) {
                first_[static_cast<std::size_t>(keys[row])] = static_cast<std::uint32_t>(row);
                group = 0;
            }
            if (++group > 1024) throw std::runtime_error("Source key group exceeds the explicit SSB oracle bound");
        }
    }

    void consume(std::int64_t key, std::int64_t revenue) {
        if (key < 0 || static_cast<std::uint64_t>(key) >= first_.size())
            throw std::runtime_error("Answer key is outside the source range");
        for (std::size_t row = first_[static_cast<std::size_t>(key)];
             row < keys_.size() && keys_[row] == key; ++row) {
            if (!used_[row] && revenue_[row] == revenue) {
                used_[row] = 1;
                return;
            }
        }
        throw std::runtime_error("Answer pair is missing from source or duplicates an already consumed row");
    }
private:
    const Column& keys_;
    const Column& revenue_;
    std::vector<std::uint32_t> first_;
    std::vector<unsigned char> used_;
};

template<class Consumer>
std::uint64_t answer(char separator, bool pair, std::uint64_t expected_rows, Consumer consume) {
    std::string line;
    if (!std::getline(std::cin, line)) throw std::runtime_error("Missing native column header");
    strip_record_ending(line);
    if (std::count(line.begin(), line.end(), separator) != (pair ? 1 : 0))
        throw std::runtime_error("Wrong answer column count");
    std::uint64_t rows = 0;
    while (std::getline(std::cin, line)) {
        strip_record_ending(line);
        const auto split = line.find(separator);
        if ((!pair && split != std::string::npos) ||
            (pair && (split == std::string::npos || line.find(separator, split + 1) != std::string::npos)))
            throw std::runtime_error("Answer row width differs");
        if (rows == expected_rows) throw std::runtime_error("Answer contains extra rows");
        const std::string_view value(line);
        consume(integer(value.substr(0, split)), pair ? integer(value.substr(split + 1)) : 0);
        ++rows;
    }
    if (!std::cin.eof()) throw std::runtime_error("Answer stream failed");
    if (rows != expected_rows) throw std::runtime_error("Answer is truncated or missing rows");
    return rows;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("Usage: checker key|pair|diff NATIVE_DIR csv|tsv < full_answer");
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        const std::string mode(argv[1]), format(argv[3]);
        const std::filesystem::path data(argv[2]);
        if (format != "csv" && format != "tsv") throw std::runtime_error("Unsupported answer format");
        const char separator = format == "csv" ? ',' : '\t';
        std::uint64_t rows = 0;
        if (mode == "pair") {
            const auto keys = column(data / "LINEORDER0"), revenue = column(data / "LINEORDER12");
            Pairs expected(keys, revenue);
            rows = answer(separator, true, keys.size(), [&](auto key, auto value) { expected.consume(key, value); });
        } else if (mode == "key") {
            const auto keys = column(data / "LINEORDER0");
            Histogram expected(keys);
            rows = answer(separator, false, keys.size(), [&](auto key, auto) { expected.consume(key); });
        } else if (mode == "diff") {
            const auto revenue = column(data / "LINEORDER12"), supply = column(data / "LINEORDER13");
            Histogram expected(revenue, &supply);
            rows = answer(separator, false, revenue.size(), [&](auto value, auto) { expected.consume(value); });
        } else {
            throw std::runtime_error("Unsupported projection mode");
        }
        std::cout << "{\"success\":true,\"rows\":" << rows << ",\"exact_multiset\":true}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
