#pragma once
/** @file @brief Один строгий разбор положительного UInt64 для опытных программ. */
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace db::repair {
inline std::uint64_t positiveUnsigned(std::string_view text, const char* message) {
    std::uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !value)
        throw std::runtime_error(message);
    return value;
}
}
