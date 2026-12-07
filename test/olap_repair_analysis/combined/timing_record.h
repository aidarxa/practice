#pragma once
#include "cli/startup_timing.h"
#include "../rowrefs/rowref_state.h"
#include <filesystem>
namespace db::repair::combined {
/** @brief Только запись уже измеренных величин, без таймеров и вычисления сумм. */
void writeTiming(const QueryResult&, const cli::StartupTimingStats&, const rows::FetchStats&,
                 const std::filesystem::path&);
}
