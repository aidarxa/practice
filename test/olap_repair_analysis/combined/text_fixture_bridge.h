#pragma once
#include "../rowrefs/rowref_state.h"
#include <iosfwd>
namespace db::repair::combined {
/** @brief Только адаптер прежнего GPU-примера к CPU-owned результату R1. */
bool emitReferenceResult(ExecutionContext&, std::ostream&);
}
