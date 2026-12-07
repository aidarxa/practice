#include "page_limits.h"
#include "core/module_contract_v2.h"
#include "../positive_uint.h"
#include <sstream>

namespace db::repair::rows {
std::uint64_t positiveBudget(const char* text, std::uint64_t fallback) {
    if (!text) return fallback;
    return positiveUnsigned(text, "R1 budget must be a positive UInt64 byte count");
}
std::uint64_t availableHostBytes(std::istream& input) {
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string name, unit;
        std::uint64_t kib = 0;
        if (!(fields >> name) || name != "MemAvailable:") continue;
        if (!(fields >> kib >> unit) || unit != "kB") throw std::runtime_error("Invalid MemAvailable format");
        return checkedSizeMultiply(kib, 1024);
    }
    throw std::runtime_error("R1 requires MemAvailable or an explicit host budget");
}
std::uint64_t estimatedHostBytes(const PageSpec& spec, std::uint64_t rows) {
    std::uint64_t row_bytes = 0;
    for (std::size_t i = 0; i < spec.types.size(); ++i) {
        const auto text_bytes = checkedSizeAdd(sizeof(std::string),
            checkedSizeAdd(checkedSizeMultiply(spec.text_widths.at(i), 2), 1 + 2 * sizeof(void*)));
        row_bytes = checkedSizeAdd(row_bytes, spec.types[i] == DB_TYPE_TEXT ? text_bytes : 16);
    }
    return checkedSizeMultiply(rows, row_bytes);
}
std::uint64_t maximumPageRows(const PageSpec& spec, std::uint64_t bytes) {
    std::uint64_t row_bytes = spec.types.size(); // byte validity for every column
    for (const auto type : spec.types) row_bytes = checkedSizeAdd(row_bytes, abi2::kernelTypeBytes(type));
    if (!row_bytes || bytes < row_bytes) throw std::runtime_error("R1 page budget cannot hold one value row");
    return bytes / row_bytes;
}
}
