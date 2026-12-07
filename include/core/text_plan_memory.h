#pragma once
/** @file @brief Structural memory policy for native Text plans; no GPU pointers or SQL values. */
#include "core/execution_plan.h"

class Catalog;
namespace db {
struct PlannedQuery;
class AggregateNode;
namespace text_plan {
/** @brief Only source row IDs narrow; counts, offsets, representatives and SQL values do not. */
uint32_t sourceRowIdType(uint64_t source_rows);
/** @brief The checked lifetime policy excludes aliases, runtime branches and loops. */
bool directTextPlan(const ExecutionPlan& plan);
/** @brief At most one group per source-key value; never specialize on current SQL parameters. */
void boundGroupCapacity(PlannedQuery& query, const AggregateNode& aggregate, const Catalog& catalog);

struct ScratchEnsurePoint {
    std::string buffer;
    size_t step;
    std::vector<std::string> release;
};
/** @brief One execution's ordered cursor; a repeated Text Ensure starts a new logical array.
 * @details This is a Text-lowering property after coalescing, not a generic
 * EnsureBuffer discard contract. Other plans keep the original HWM ownership.
 */
class ScratchReleaseCursor {
public:
    explicit ScratchReleaseCursor(const ExecutionPlan& plan);
    bool enabled() const { return enabled_; }
    const std::vector<std::string>& beforeEnsure(const std::string& buffer);
private:
    bool enabled_;
    std::vector<ScratchEnsurePoint> points_;
    size_t next_ = 0;
    const std::vector<std::string> empty_;
};
}} // namespace db::text_plan
