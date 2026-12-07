#include "page_plan.h"
#include "core/content_hash.h"
#include <algorithm>
#include <set>
#include <sstream>

namespace db::repair::rows {
namespace {
struct Shape { std::vector<std::uint32_t> types; std::vector<std::uint64_t> widths; bool nullable = false; };
void scanShape(const OperatorNode& node, const Catalog& catalog, Shape& shape) {
    if (node.getType() == OperatorType::TABLE_SCAN) {
        const auto& table = catalog.getTableMetadata(static_cast<const TableScanNode&>(node).table_name);
        for (const auto& name : table.getColumnNames()) {
            const auto storage = table.getColumnStorage(name);
            shape.types.push_back(storage.isNumeric() ? DB_TYPE_INT64 : static_cast<std::uint32_t>(DB_TYPE_TEXT));
            shape.widths.push_back(storage.isNumeric() ? 0 : storage.width);
            shape.nullable |= table.isColumnNullable(name);
        }
    }
    for (const auto& child : node.getChildren()) scanShape(*child, catalog, shape);
}
std::optional<Shape> shapeFor(const OperatorNode& root, const Catalog& catalog) {
    if (root.getType() != OperatorType::PROJECTION) return {};
    const auto& projection = static_cast<const ProjectionNode&>(root);
    if (projection.select_exprs.size() != 1 || projection.select_exprs.front()->getType() != ExprType::STAR) return {};
    Shape shape;
    scanShape(root, catalog, shape);
    if (shape.nullable || shape.types.empty()) return {};
    return shape;
}
const PlanBuffer& buffer(const ExecutionPlan& plan, const std::string& name) {
    const auto found = std::find_if(plan.buffers.begin(), plan.buffers.end(), [&](const auto& value) { return value.name == name; });
    if (found == plan.buffers.end()) throw std::runtime_error("R1 undeclared projection buffer");
    return *found;
}
void replaceOne(std::string& code, const std::string& before, const std::string& after) {
    const auto at = code.find(before);
    if (at == std::string::npos || code.find(before, at + before.size()) != std::string::npos)
        throw std::runtime_error("R1 projection source no longer has the checked form");
    code.replace(at, before.size(), after);
}
std::vector<std::string> writes(const KernelBody& body) {
    std::vector<std::string> result;
    std::istringstream input(body.code);
    std::string line;
    while (std::getline(input, line)) {
        const auto at = line.find("[r]=");
        if (at != std::string::npos) result.push_back(line.substr(0, at));
    }
    return result;
}
std::size_t projectionStep(const PlannedQuery& query) {
    std::optional<std::size_t> result;
    for (std::size_t i = 0; i < query.plan.steps.size(); ++i) {
        const auto* launch = std::get_if<LaunchKernel>(&query.plan.steps[i].operation);
        if (!launch || query.plan.kernels.at(launch->kernel).name.rfind("text_projection_", 0) != 0) continue;
        if (result) throw std::runtime_error("R1 ambiguous projection");
        result = i;
    }
    if (!result) throw std::runtime_error("R1 missing projection");
    return *result;
}
void outputBuffers(PageSpec& spec, const PlannedQuery& query, std::size_t kernel, const Shape& shape) {
    const auto names = writes(query.bodies.at(kernel));
    if (names.size() != checkedSizeMultiply(shape.types.size(), 2) ||
        std::set<std::string>(names.begin(), names.end()).size() != names.size())
        throw std::runtime_error("R1 unexpected projection writes");
    for (std::size_t i = 0; i < shape.types.size(); ++i) {
        const auto& value = buffer(query.plan, names.at(2 * i));
        const auto& valid = buffer(query.plan, names.at(2 * i + 1));
        if (value.role != BufferRole::Scratch || value.type != shape.types[i] ||
            valid.role != BufferRole::Scratch || valid.type != DB_TYPE_UINT8)
            throw std::runtime_error("R1 projection output layout differs");
        spec.values.push_back(value.name);
        spec.validity.push_back(valid.name);
    }
}
bool isOutput(const PageSpec& spec, const std::string& name) {
    return std::find(spec.values.begin(), spec.values.end(), name) != spec.values.end() ||
           std::find(spec.validity.begin(), spec.validity.end(), name) != spec.validity.end();
}
std::size_t firstOutput(const ExecutionPlan& plan, const PageSpec& spec, std::size_t last) {
    std::size_t first = last;
    std::set<std::string> ensured;
    for (std::size_t i = 0; i < last; ++i) {
        const auto* ensure = std::get_if<EnsureBuffer>(&plan.steps[i].operation);
        if (!ensure) continue;
        if (!isOutput(spec, ensure->buffer)) continue;
        if (!ensured.insert(ensure->buffer).second) throw std::runtime_error("R1 output has multiple generations");
        first = std::min(first, i);
    }
    if (ensured.size() != spec.values.size() + spec.validity.size()) throw std::runtime_error("R1 incomplete output allocations");
    return first;
}
SizeExpr resultCount(const PlannedQuery& query, std::size_t kernel, std::size_t end) {
    const auto name = "range_items_" + query.bodies.at(kernel).name;
    for (std::size_t i = end; i > 0; --i) {
        const auto* scalar = std::get_if<SetScalar>(&query.plan.steps[i - 1].operation);
        if (scalar && scalar->name == name) return scalar->value;
    }
    throw std::runtime_error("R1 missing projection range assignment");
}
void pageBuffer(PageSpec& spec, const ExecutionPlan& source, const std::string& name) {
    auto declaration = buffer(source, name);
    if (declaration.role == BufferRole::Scratch && !isOutput(spec, name)) {
        spec.references.push_back(name);
        declaration.role = BufferRole::External;
        declaration.external_name = std::string(referencePrefix) + name;
    }
    spec.plan.buffers.push_back(std::move(declaration));
}
void pageBindings(PageSpec& spec, KernelContract& kernel, const ExecutionPlan& source) {
    for (auto& argument : kernel.arguments) {
        if (auto* name = std::get_if<std::string>(&argument.value)) {
            pageBuffer(spec, source, *name);
        } else if (argument.name == "db_range_items" && argument.schema.kind == DB_ARG_SCALAR &&
                   argument.schema.type == DB_TYPE_UINT64 && std::holds_alternative<SizeExpr>(argument.value)) {
            argument.value = variable(countScalar);
        } else throw std::runtime_error("R1 SELECT * page unexpectedly captures a SQL parameter/scalar");
    }
    kernel.arguments.push_back({beginScalar, {DB_ARG_SCALAR, DB_TYPE_UINT64, DB_ACCESS_READ, 0}, variable(beginScalar)});
}
std::string identity(const KernelContract& kernel, const KernelBody& body, const PageSpec& spec) {
    std::ostringstream key;
    key << body.code.size() << ':' << body.code << ':' << body.threads;
    for (const auto& argument : kernel.arguments)
        key << ':' << argument.name.size() << ':' << argument.name << ':' << argument.schema.kind << ':' << argument.schema.type
            << ':' << argument.schema.access << ':' << argument.schema.flags << ':' << argument.legacy_cpp_type.size() << ':' << argument.legacy_cpp_type;
    for (const auto& declaration : spec.plan.buffers)
        key << ':' << declaration.name.size() << ':' << declaration.name << ':' << declaration.type << ':'
            << static_cast<unsigned>(declaration.role) << ':' << declaration.external_name.size() << ':' << declaration.external_name;
    for (const auto width : spec.text_widths) key << ':' << width;
    return std::string(pagePrefix) + contentHash(key.str());
}
void pageSteps(PageSpec& spec, const KernelBody& body) {
    spec.plan.tuple_size = spec.types.size();
    spec.plan.steps = {SetScalar{beginScalar, 0}, SetScalar{countScalar, 0}};
    for (std::size_t i = 0; i < spec.values.size(); ++i) {
        spec.plan.steps.emplace_back(EnsureBuffer{spec.values[i], variable(countScalar)});
        spec.plan.steps.emplace_back(EnsureBuffer{spec.validity[i], variable(countScalar)});
    }
    spec.plan.steps.emplace_back(LaunchKernel{0, ceilDiv(variable(countScalar), body.threads), body.threads, 0});
}
}
std::optional<PageSpec> splitProjection(PlannedQuery& original, const OperatorNode& root, const Catalog& catalog) {
    const auto shape = shapeFor(root, catalog);
    if (!shape) return {};
    auto query = original;
    const auto step = projectionStep(query);
    const auto kernel = std::get<LaunchKernel>(query.plan.steps[step].operation).kernel;
    PageSpec spec;
    spec.types = shape->types; spec.text_widths = shape->widths;
    outputBuffers(spec, query, kernel, *shape);
    const auto first = firstOutput(query.plan, spec, step);
    const auto rows = resultCount(query, kernel, step);
    auto& contract = query.plan.kernels.at(kernel);
    auto& body = query.bodies.at(kernel);
    if (body.kind != KernelBody::Kind::Range || !body.threads) throw std::runtime_error("R1 projection requires a nonzero range block");
    replaceOne(body.code, "const auto r=gid[0];", std::string("const auto page_r=gid[0]; const auto r=page_r+") + beginScalar + ";");
    for (const auto& name : spec.values) replaceOne(body.code, name + "[r]=", name + "[page_r]=");
    for (const auto& name : spec.validity) replaceOne(body.code, name + "[r]=", name + "[page_r]=");
    pageBindings(spec, contract, query.plan);
    body.range_items = variable(countScalar);
    body.scalar_captures.push_back(beginScalar);
    spec.key = identity(contract, body, spec);
    contract.name = body.name = spec.key;
    spec.plan.kernels.push_back(contract);
    pageSteps(spec, body);
    query.plan.steps.erase(query.plan.steps.begin() + first, query.plan.steps.end());
    query.plan.steps.emplace_back(PublishResult{rows, rows * spec.types.size(), true, 0});
    query.plan.kernels.resize(kernel + 1);
    query.bodies.resize(kernel + 1);
    original = std::move(query);
    return spec;
}
std::optional<std::size_t> pageKernel(const ExecutionPlan& plan) {
    for (std::size_t i = 0; i < plan.kernels.size(); ++i)
        if (plan.kernels[i].name.rfind(pagePrefix, 0) == 0) return i;
    return {};
}
bool isPageExecution(const ExecutionPlan& plan) {
    if (plan.kernels.size() != 1 || !pageKernel(plan)) return false;
    return std::any_of(plan.steps.begin(), plan.steps.end(), [](const auto& step) {
        return std::holds_alternative<LaunchKernel>(step.operation);
    });
}
void setWindow(ExecutionPlan& plan, std::uint64_t offset, std::uint64_t count, std::uint64_t total) {
    if (offset > total || count > total - offset) throw std::out_of_range("R1 page outside logical rows");
    std::get<SetScalar>(plan.steps.at(0).operation).value = offset;
    std::get<SetScalar>(plan.steps.at(1).operation).value = count;
}
}
