#pragma once
/** @file @brief Выбор согласованной связки, без расширения M1 на сложные планы. */
#include "../memory/plan_policy.h"
#include "../having/variants.h"

namespace db::repair::combined {
bool directTextPlan(const ExecutionPlan&);
bool releaseAllowed(const ExecutionPlan&, memory::Variant);
/** @brief H1 и безопасная граница групп; R1 подключается далее прежним слоем. */
void apply(PlannedQuery&, const AggregateNode*, const OperatorNode&, const Catalog&, memory::Variant);
}
