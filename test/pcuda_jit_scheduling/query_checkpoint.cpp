/** @file @brief Diagnostic only: correlate CLI query boundaries with the flushed PCUDA ledger. */
#include "db/database_instance.h"
#include "core/content_hash.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace {
uint64_t call = 0;
void checkpoint(const char* status,const std::string& sql) {
    const auto* log=std::getenv("CRYSTAL_REPAIR_ALLOCATION_LOG");
    const auto* target=std::getenv("CRYSTAL_QUERY_CHECKPOINT_LOG");
    if (!log || !target) throw std::runtime_error("diagnostic checkpoint paths required");
    std::ofstream out(target,std::ios::app);
    out<<"{\"call\":"<<call<<",\"status\":\""<<status<<"\",\"sql_sha256\":\""
       <<db::contentHash(sql)<<"\",\"allocation_log_bytes\":"<<std::filesystem::file_size(log)<<"}\n";
    out.close();
    if (!out) throw std::runtime_error("cannot write query checkpoint");
}
}
db::QueryResult realQuery(db::DatabaseInstance*,const std::string&,const db::QueryFetchOptions&)
    asm("__real__ZN2db16DatabaseInstance12executeQueryERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKNS_17QueryFetchOptionsE");
db::QueryResult observedQuery(db::DatabaseInstance*,const std::string&,const db::QueryFetchOptions&)
    asm("__wrap__ZN2db16DatabaseInstance12executeQueryERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKNS_17QueryFetchOptionsE");
db::QueryResult observedQuery(db::DatabaseInstance* instance,const std::string& sql,const db::QueryFetchOptions& options) {
    checkpoint("before",sql);
    try {
        auto result=realQuery(instance,sql,options);
        checkpoint("success",sql);
        call=db::checkedSizeAdd(call,1);
        return result;
    } catch (...) {
        checkpoint("error",sql);
        call=db::checkedSizeAdd(call,1);
        throw;
    }
}
