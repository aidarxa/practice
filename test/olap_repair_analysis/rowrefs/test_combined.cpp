int r1PlanChecks();
int r1OwnerChecks();
int main() {
    const auto plan = r1PlanChecks();
    return plan ? plan : r1OwnerChecks();
}
