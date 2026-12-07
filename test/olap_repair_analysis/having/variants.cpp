/** @file
 * @brief Малые независимые изменения уже сгенерированного C++ для опыта HAVING.
 * @details H1 использует существующий подсчёт входных значений в блоке: если
 * значение было, записывает биты ключа и суммы. H2 меняет только выражение HAVING,
 * сохраняя проверку существования группы и всех параметров. В обоих исправленных
 * вариантах локальный список групп также получает volatile: иначе нынешний
 * toolchain искажает 64-битные номера (отдельная безопасная GPU-регрессия).
 * SQL здесь не разбирается: разрешение колонок уже сделал движок.
 */
#include "variants.h"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace db::repair {
namespace {
const AggregateNode* aggregate(const OperatorNode& node) {
    if (node.getType() == OperatorType::AGGREGATE)
        return &static_cast<const AggregateNode&>(node);
    for (const auto& child : node.getChildren())
        if (const auto* found = aggregate(*child)) return found;
    return nullptr;
}

bool numericNonNullColumn(const ExprNode& expression, const Catalog& catalog) {
    if (expression.getType() != ExprType::COLUMN_REF) return false;
    const auto& column = static_cast<const ColumnRefExpr&>(expression);
    const auto& table = catalog.getTableMetadata(column.table_name);
    return table.getColumnStorage(column.column_name).isNumeric() &&
           !table.isColumnNullable(column.column_name);
}

bool singleGroupedSum(const AggregateNode& node) {
    return node.having_predicate && node.group_by_exprs.size() == 1 &&
           node.aggregates.size() == 1 && node.aggregates.front().isSum();
}

bool supported(const OperatorNode& root, const Catalog& catalog) {
    const auto* node = aggregate(root);
    if (!node) return false;
    if (!singleGroupedSum(*node)) return false;
    return numericNonNullColumn(*node->group_by_exprs.front(), catalog) &&
           numericNonNullColumn(*node->aggregates.front().agg_expr, catalog);
}

/** @brief Изменившаяся форма генератора должна остановить опыт, не дать иной код. */
std::size_t uniquePosition(const std::string& code, const std::string& needle) {
    const auto at = code.find(needle);
    if (at == std::string::npos) throw std::runtime_error("Не найден ожидаемый участок сгенерированного C++");
    if (code.find(needle, at+needle.size()) != std::string::npos)
        throw std::runtime_error("Ожидаемый участок сгенерированного C++ неоднозначен");
    return at;
}

KernelArgumentBinding flagsArgument(const ExecutionPlan& plan) {
    const auto found = std::find_if(plan.buffers.begin(), plan.buffers.end(),
        [](const auto& buffer) { return buffer.name == "d_result_validity"; });
    if (found == plan.buffers.end()) throw std::runtime_error("В плане нет массива признаков результата");
    if (found->role != BufferRole::ResultValidity || found->type != DB_TYPE_UINT64)
        throw std::runtime_error("Неверная схема массива признаков результата");
    return {found->name, {DB_ARG_BUFFER, DB_TYPE_UINT64, DB_ACCESS_READ_WRITE, 0},
            found->name, "std::uint64_t"};
}

/** @brief Дополнительное GPU-выделение не нужно: массив уже выделяет прежний план. */
void recordFlags(PlannedQuery& query) {
    const auto found = std::find_if(query.bodies.begin(), query.bodies.end(), [](const auto& body) {
        return body.code.find("local_agg_0[") != std::string::npos &&
               body.code.find("d_result_validity") == std::string::npos;
    });
    if (found == query.bodies.end()) return;
    const std::string update =
        "db::atomicAggregate<std::int64_t,db::AggregateOp::Sum>(d_result[(unsigned long long)aggregate_group * 2 + 1],static_cast<std::int64_t>(agg_val_0));";
    const auto at = uniquePosition(found->code, update);
    const auto binding = flagsArgument(query.plan);
    const auto code = update +
        "\n// repair-having-record-v1: оба входа доказанно не NULL.\n"
        "db::atomic_set_valid_bit(d_result_validity, (unsigned long long)aggregate_group * 2);\n"
        "db::atomic_set_valid_bit(d_result_validity, (unsigned long long)aggregate_group * 2 + 1);";
    const auto index = static_cast<std::size_t>(found-query.bodies.begin());
    query.plan.kernels.at(index).arguments.push_back(binding);
    found->code.replace(at, update.size(), code);
}

void replaceAll(std::string& text, const std::string& before, const std::string& after) {
    std::size_t at = 0;
    while ((at = text.find(before, at)) != std::string::npos) {
        text.replace(at, before.size(), after);
        at += after.size();
    }
}

/** @brief Изменяется только HAVING; биты существования групп и сортировка прежние. */
void inferFlags(PlannedQuery& query) {
    const auto found = std::find_if(query.bodies.begin(), query.bodies.end(),
        [](const auto& body) { return body.name == "AggregateSmallFusedMaterialize"; });
    if (found == query.bodies.end()) return;
    const auto begin = uniquePosition(found->code, "bool having_pass = ");
    const auto end = found->code.find(';', begin);
    if (end == std::string::npos) throw std::runtime_error("Не завершено выражение HAVING");
    auto expression = found->code.substr(begin, end-begin);
    for (unsigned slot = 0; slot < 2; ++slot)
        replaceAll(expression, "db::bitmap_valid_at(d_result_validity, base + "+std::to_string(slot)+")", "true");
    found->code.replace(begin, end-begin, expression);
}

/** @brief Сохраняет тип и алгоритм; обходит подтверждённое искажение списка на RX. */
void preserveGroupIndices(PlannedQuery& query) {
    const auto found = std::find_if(query.bodies.begin(), query.bodies.end(),
        [](const auto& body) { return body.name == "AggregateSmallFusedMaterialize"; });
    if (found == query.bodies.end()) return;
    const std::string declaration = "std::uint64_t aggregate_indices[";
    if (found->code.find("volatile " + declaration) != std::string::npos) return;
    found->code.insert(uniquePosition(found->code, declaration), "volatile ");
}
}

HavingVariant parseHavingVariant(std::string_view name) {
    if (name == "original") return HavingVariant::Original;
    if (name == "record") return HavingVariant::RecordValueFlags;
    if (name == "infer") return HavingVariant::InferValueFlags;
    throw std::runtime_error("Неизвестный вариант отдельного опыта HAVING");
}

PlannedQuery withHavingVariant(const PlannedQuery& source, const OperatorNode& root,
                              const Catalog& catalog, HavingVariant variant) {
    auto result = source;
    if (variant == HavingVariant::Original) return result;
    if (!supported(root, catalog)) return result;
    if (variant == HavingVariant::RecordValueFlags) recordFlags(result);
    else if (variant == HavingVariant::InferValueFlags) inferFlags(result);
    else throw std::runtime_error("Неверное значение типа HavingVariant");
    preserveGroupIndices(result);
    return result;
}

void applyHavingExperiment(PlannedQuery& query, const OperatorNode& root, const Catalog& catalog) {
    const auto* selected = std::getenv("CRYSTAL_REPAIR_VARIANT");
    const auto variant = selected ? parseHavingVariant(selected) : HavingVariant::Original;
    if (variant == HavingVariant::Original) return;
    query = withHavingVariant(query, root, catalog, variant);
}
} // namespace db::repair
