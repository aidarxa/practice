#pragma once
/** @file
 * @brief Только опыт: доказанные границы временных массивов и числа групп.
 * @details Здесь нет указателей GPU, освобождения памяти, текущих параметров или
 * разбора C++. В нынешнем coalesceScratch повторный Ensure слота соответствует
 * другому логическому массиву с непересекающимся использованием. Это свойство
 * именно Text-lowering, не новое правило общего API EnsureBuffer.
 * Освобождение исполняет отдельная копия backend через прежние RAII-владельцы.
 */
#include "core/operators.h"
#include "core/physical_planner.h"
#include <string_view>

namespace db::repair::memory {
enum class Variant { Original, Release, BoundGroups, Combined, CompactRows, CompactCombined };
Variant parseVariant(std::string_view);
Variant selectedVariant();
bool releases(Variant);
bool boundsGroups(Variant);
/** @brief Выбор ширины только исходных row IDs, не SQL-значений/счётчиков. */
std::uint32_t rowIdType(std::uint64_t source_rows, Variant);

struct EnsurePoint {
    std::string buffer;
    std::size_t step;
    std::vector<std::string> release;
};

/** @brief Для нынешнего Text-lowering: прямой план без aliases/ветвлений/циклов. */
std::vector<EnsurePoint> releaseSchedule(const ExecutionPlan&);

/** @brief Проверяет соответствие реального порядка Ensure заранее разобранному. */
class ReleaseCursor {
public:
    ReleaseCursor(const ExecutionPlan&, bool enabled);
    const std::vector<std::string>& beforeEnsure(const std::string&);
    bool enabled() const { return enabled_; }
private:
    bool enabled_;
    std::size_t next_ = 0;
    std::vector<EnsurePoint> points_;
    std::vector<std::string> empty_;
};

/** @brief Один исходный ключ: distinct значений не больше числа исходных строк.
 * @details Меняется только SetScalar ёмкости. Код ядра, его аргументы, NULL и
 * число SQL-строк не меняются; исходное ограничение по числу входов сохраняется.
 */
bool boundGroupCapacity(PlannedQuery&, const AggregateNode*, const Catalog&);
void applyGroupExperiment(PlannedQuery&, const AggregateNode*, const Catalog&);
} // namespace db::repair::memory
