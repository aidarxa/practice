#pragma once
/** @file @brief Полная диагностическая запись Int64/Text, включая старый dense layout. */
#include "core/execution.h"
#include <filesystem>
namespace db::repair::combined {
void dumpComplete(const QueryResult&, const std::filesystem::path&);
}
