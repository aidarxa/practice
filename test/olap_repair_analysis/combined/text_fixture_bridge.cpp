#include "text_fixture_bridge.h"
#include <iomanip>
#include <ostream>

namespace db::repair::combined {
bool emitReferenceResult(ExecutionContext& context, std::ostream& out) {
    if (!rows::available(context)) return false;
    QueryResult result;
    result.columns = context.result_columns_;
    result.column_names = context.result_column_names_;
    result.tuple_size = context.tuple_size_;
    rows::fetch(result, context, QueryFetchOptions{});
    out << "__TEXT_ROWS__ " << result.row_count << ' ' << result.columns.size() << '\n';
    for (std::size_t row = 0; row < result.row_count; ++row) {
        for (std::size_t column = 0; column < result.columns.size(); ++column) {
            if (column) out << '\t';
            if (result.columns[column].type == LogicalType::Text) {
                out << 'T';
                for (const unsigned char byte : result.column_text.at(column).at(row))
                    out << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte);
                out << std::dec;
            } else {
                if (result.columns[column].type != LogicalType::Int64)
                    throw std::runtime_error("Unexpected R1 fixture numeric type");
                out << 'I' << result.column_i64.at(column).at(row);
            }
        }
        out << '\n';
    }
    const auto& events = context.timing_.module_events;
    out << "__TEXT_EVENTS__ " << events.plan_codegen << ' ' << events.module_codegen << ' '
        << events.compiler << ' ' << events.linker << ' ' << events.loads << ' ' << events.symbols << '\n';
    return true;
}
}
