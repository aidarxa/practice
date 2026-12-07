#pragma once
/** @file @brief Только опыт: отделить одну порцию SELECT * от готовых row IDs.
 * Чистое преобразование плана; здесь нет GPU-указателей, выделений или SQL-значений.
 */
#include "core/operators.h"
#include "core/physical_planner.h"
#include <optional>

namespace db::repair::rows {
inline constexpr const char* pagePrefix = "text_rowrefs_page_";
inline constexpr const char* beginScalar = "repair_page_begin";
inline constexpr const char* countScalar = "repair_page_count";
inline constexpr const char* referencePrefix = "repair_rowref:";
struct PageSpec {
    std::string key;
    ExecutionPlan plan;
    std::vector<std::string> values, validity, references;
    std::vector<std::uint32_t> types;
    std::vector<std::uint64_t> text_widths;
};
/** @brief На первом шаге только SELECT * без сортировки/LIMIT и nullable outputs.
 * Неподдержанная форма остаётся исходной. Повреждённая поддержанная форма
 * отвергается до изменения переданного плана.
 */
std::optional<PageSpec> splitProjection(PlannedQuery&, const OperatorNode&, const Catalog&);
std::optional<std::size_t> pageKernel(const ExecutionPlan&);
bool isPageExecution(const ExecutionPlan&);
void setWindow(ExecutionPlan&, std::uint64_t offset, std::uint64_t count, std::uint64_t total);
}
