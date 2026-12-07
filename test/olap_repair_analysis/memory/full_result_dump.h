#pragma once
/** @file @brief Диагностический native dump только полного nonnullable ответа.
 * Файлы имеют host little-endian формат данного стенда, не новый storage/ABI.
 */
#include "core/execution.h"
#include <filesystem>

namespace db::repair::memory {
void dumpFullResult(const QueryResult&, const std::filesystem::path&);
}
