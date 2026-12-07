#pragma once
/** @file
 * @brief Отдельные опыты над кодом HAVING, уже созданным настоящим движком.
 * @details «Признак значения» означает бит: ячейка содержит значение, а не NULL.
 * Опыт не меняет SQL, параметры, порядок действий, исходные данные или ABI.
 * Применение возвращает новую копию: ошибка проверки не портит исходный план.
 */
#include "core/operators.h"
#include "core/physical_planner.h"
#include <string_view>

namespace db::repair {
/** @brief Выбор неизменённого кода либо одной причины изменения. */
enum class HavingVariant { Original, RecordValueFlags, InferValueFlags };

/** @brief Разобрать внешний выбор один раз на границе; неизвестное имя запрещено. */
HavingVariant parseHavingVariant(std::string_view name);

/**
 * @brief Изменить только поддержанную форму: один числовой ключ, одна непустая SUM.
 * @details «Непустая» здесь — доказанное свойство входной колонки, не текущей суммы
 * и не значения SQL-параметра. Фильтрация отсутствующих групп остаётся прежней.
 * Другие формы сохраняются без изменения. Повторное применение не добавляет код.
 */
PlannedQuery withHavingVariant(const PlannedQuery& source, const OperatorNode& root,
                              const Catalog& catalog, HavingVariant variant);

/** @brief Единственная точка подключения в отдельной копии QueryEngine. */
void applyHavingExperiment(PlannedQuery& query, const OperatorNode& root, const Catalog& catalog);
} // namespace db::repair
