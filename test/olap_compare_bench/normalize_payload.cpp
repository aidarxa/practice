// Offline exact normalization of native CSV/TSV, not a query or a performance timer.
#include <charconv>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
struct Cell {
    std::string value;
    bool null = false;
};
using Row = std::vector<Cell>;
constexpr std::size_t max_cell = 64ULL * 1024 * 1024;
constexpr std::size_t max_columns = 256;

void append(std::string& value, char byte) {
    if (value.size() == max_cell) throw std::runtime_error("Cell exceeds offline safety bound");
    value.push_back(byte);
}

void push(Row& row, Cell& cell) {
    if (row.size() == max_columns) throw std::runtime_error("Too many result columns");
    row.push_back(std::move(cell));
    cell = {};
}

bool csv(Row& row) {
    row.clear();
    Cell cell;
    bool quoted = false, closed = false, was_quoted = false, started = false;
    std::string line;
    while (std::getline(std::cin, line)) {
        started = true;
        const bool newline = !std::cin.eof();
        for (std::size_t i = 0; i < line.size(); ++i) {
            const char ch = line[i];
            if (quoted) {
                if (ch == '"') {
                    if (i + 1 < line.size() && line[i + 1] == '"') {
                        append(cell.value, '"');
                        ++i;
                    } else {
                        quoted = false;
                        closed = true;
                    }
                } else {
                    append(cell.value, ch);
                }
            } else if (ch == ',') {
                cell.null = !was_quoted && cell.value == "\\N";
                push(row, cell);
                closed = was_quoted = false;
            } else if (ch == '\r' && i + 1 == line.size() && newline) {
                // Native record CRLF, not a character inside a quoted Text value.
            } else if (ch == '"' && cell.value.empty() && !closed) {
                quoted = was_quoted = true;
            } else {
                if (closed || ch == '"') throw std::runtime_error("Malformed CSV quoting");
                append(cell.value, ch);
            }
        }
        if (!quoted) {
            cell.null = !was_quoted && cell.value == "\\N";
            push(row, cell);
            return true;
        }
        if (!newline) throw std::runtime_error("Truncated quoted CSV cell");
        append(cell.value, '\n');
    }
    if (started || !std::cin.eof()) throw std::runtime_error("Incomplete CSV record");
    return false;
}

std::string unescape(std::string_view input) {
    std::string output;
    output.reserve(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        char ch = input[i];
        if (ch == '\\') {
            if (++i == input.size()) throw std::runtime_error("Truncated TSV escape");
            switch (input[i]) {
                case '0': ch = '\0'; break;
                case 'a': ch = '\a'; break;
                case 'b': ch = '\b'; break;
                case 'f': ch = '\f'; break;
                case 'n': ch = '\n'; break;
                case 'r': ch = '\r'; break;
                case 't': ch = '\t'; break;
                case 'v': ch = '\v'; break;
                default: ch = input[i]; break;
            }
        }
        append(output, ch);
    }
    return output;
}

bool tsv(Row& row) {
    row.clear();
    std::string line;
    if (!std::getline(std::cin, line)) {
        if (!std::cin.eof()) throw std::runtime_error("TSV stream failure");
        return false;
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::size_t begin = 0;
    do {
        const auto end = line.find('\t', begin);
        const auto raw = std::string_view(line).substr(begin, end == std::string::npos ? end : end - begin);
        Cell cell{raw == "\\N" ? "" : unescape(raw), raw == "\\N"};
        push(row, cell);
        if (end == std::string::npos) break;
        begin = end + 1;
    } while (true);
    return true;
}

std::string number(std::string_view value) {
    bool negative = !value.empty() && value.front() == '-';
    if (negative) value.remove_prefix(1);
    std::uint64_t magnitude = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), magnitude);
    if (value.empty() || parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        (negative && magnitude > std::uint64_t(std::numeric_limits<std::int64_t>::max()) + 1))
        throw std::runtime_error("Invalid exact integer");
    return (negative && magnitude ? "-" : "") + std::to_string(magnitude);
}

void text(std::string& output, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char ch : value) {
        if (ch == '\\' || ch < 32 || ch == 127) {
            output += "\\x";
            output += hex[ch >> 4];
            output += hex[ch & 15];
        } else {
            output += static_cast<char>(ch);
        }
    }
}

void cell(std::string& output, const Cell& value, const std::string& type) {
    if (value.null) {
        output += "n";
    } else if (type == "integer") {
        output += "i" + number(value.value);
    } else if (type == "text") {
        output += "t";
        text(output, value.value);
    } else if (type == "boolean") {
        if (value.value == "1" || value.value == "true") output += "b1";
        else if (value.value == "0" || value.value == "false") output += "b0";
        else throw std::runtime_error("Invalid Boolean");
    } else {
        throw std::runtime_error("Large Float64 answers require a separate tolerant comparator");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: normalize csv|tsv integer,text,... < full_answer");
        const std::string format = argv[1], types_text = argv[2];
        if (format != "csv" && format != "tsv") throw std::runtime_error("Unknown native format");
        std::vector<std::string> types;
        std::size_t begin = 0;
        do {
            const auto end = types_text.find(',', begin);
            types.push_back(types_text.substr(begin, end == std::string::npos ? end : end - begin));
            if (end == std::string::npos) break;
            begin = end + 1;
        } while (true);
        if (types.empty() || types.size() > max_columns) throw std::runtime_error("Invalid output schema");
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        const auto read = format == "csv" ? csv : tsv;
        Row row;
        if (!read(row) || row.size() != types.size()) throw std::runtime_error("Missing or wrong-width header");
        std::uint64_t rows = 0;
        std::string output;
        while (read(row)) {
            if (row.size() != types.size()) throw std::runtime_error("Wrong row width");
            output.clear();
            for (std::size_t i = 0; i < row.size(); ++i) {
                if (i) output += '\t';
                cell(output, row[i], types[i]);
            }
            output += '\n';
            std::cout.write(output.data(), static_cast<std::streamsize>(output.size()));
            if (!std::cout || rows == std::numeric_limits<std::uint64_t>::max())
                throw std::runtime_error("Output failure or row-count overflow");
            ++rows;
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("Output flush failed");
        std::cerr << "rows=" << rows << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
