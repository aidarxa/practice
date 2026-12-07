#include "allocation_ledger.h"
#include "../test_main.h"
#include <limits>

namespace {
using namespace db::repair::memory;
void verify(bool value) {
    if (!value) throw std::runtime_error("Independent allocation ledger check failed");
}
template<class Action> void invalid(const Action& action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Invalid allocation ledger action was accepted");
}
void independentKindsAndTransientPeak() {
    AllocationLedger ledger;
    int a, b, host;
    ledger.allocated(&a, 100, AllocationKind::Device);
    ledger.allocated(&host, 700, AllocationKind::Pinned);
    ledger.allocated(&b, 160, AllocationKind::Device);
    verify(ledger.freed(&a, AllocationKind::Device) == 100);
    const auto& device = ledger.totals(AllocationKind::Device);
    verify(device.live == 160 && device.peak == 260 && device.allocations == 2 && device.frees == 1);
    verify(ledger.totals(AllocationKind::Pinned).live == 700);
    invalid([&] { ledger.freed(&host, AllocationKind::Device); });
    verify(ledger.owners() == 2 && ledger.totals(AllocationKind::Pinned).live == 700);
    ledger.freed(&host, AllocationKind::Pinned);
    ledger.freed(&b, AllocationKind::Device);
    verify(ledger.owners() == 0 && device.live == 0 && device.peak == 260);
    ledger.allocated(&a, 5, AllocationKind::Device);
    verify(device.live == 5 && device.peak == 260);
    ledger.freed(&a, AllocationKind::Device);
}
void invalidPointersAndOverflowDoNotChangeLedger() {
    AllocationLedger ledger;
    int a, b;
    invalid([&] { ledger.allocated(nullptr, 1, AllocationKind::Device); });
    ledger.allocated(&a, std::numeric_limits<std::uint64_t>::max(), AllocationKind::Device);
    invalid([&] { ledger.allocated(&a, 1, AllocationKind::Device); });
    invalid([&] { ledger.allocated(&b, 1, AllocationKind::Device); });
    invalid([&] { ledger.freed(&b, AllocationKind::Device); });
    verify(ledger.owners() == 1 && ledger.totals(AllocationKind::Device).allocations == 1);
    ledger.freed(&a, AllocationKind::Device);
    invalid([&] { ledger.freed(&a, AllocationKind::Device); });
    verify(ledger.totals(AllocationKind::Device).live == 0);
}
void duplicateCannotMasqueradeAsGrowth() {
    AllocationLedger ledger;
    int a;
    ledger.allocated(&a, 12, AllocationKind::Device);
    invalid([&] { ledger.allocated(&a, 18, AllocationKind::Device); });
    const auto& device = ledger.totals(AllocationKind::Device);
    verify(ledger.owners() == 1 && device.live == 12 && device.peak == 12 && device.allocations == 1);
    ledger.freed(&a, AllocationKind::Device);
    verify(device.live == 0 && ledger.owners() == 0);
}
}
int main() {
    return db::repair::tests::run({independentKindsAndTransientPeak, invalidPointersAndOverflowDoNotChangeLedger,
                                 duplicateCannotMasqueradeAsGrowth},
                                "Independent allocation ledger checks passed");
}
