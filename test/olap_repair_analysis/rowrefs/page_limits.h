#pragma once
/** @file @brief Проверяемые расчёты порции и предварительной оценки памяти CPU.
 * Оценка учитывает запас для std::string, но не является измерением RSS.
 */
#include "page_plan.h"
#include <istream>

namespace db::repair::rows {
std::uint64_t positiveBudget(const char* text, std::uint64_t fallback);
std::uint64_t availableHostBytes(std::istream&);
std::uint64_t estimatedHostBytes(const PageSpec&, std::uint64_t rows);
std::uint64_t maximumPageRows(const PageSpec&, std::uint64_t bytes);
}
