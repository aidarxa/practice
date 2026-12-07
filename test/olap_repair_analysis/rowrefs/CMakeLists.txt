cmake_minimum_required(VERSION 3.20)
project(olap_rowrefs_experiment LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../memory" "${CMAKE_CURRENT_BINARY_DIR}/support-memory")
get_filename_component(CRYSTAL_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
get_target_property(memory_sources repair_memory_cli SOURCES)
get_target_property(base_includes repair_memory_cli INCLUDE_DIRECTORIES)
get_target_property(base_libraries repair_memory_cli LINK_LIBRARIES)
list(FILTER base_libraries EXCLUDE REGEX "CMakeFiles/db_cli.dir/src/(main|cli/|db/)")

function(r1_replace variable needle replacement)
    string(FIND "${${variable}}" "${needle}" first)
    string(FIND "${${variable}}" "${needle}" last REVERSE)
    if(first LESS 0 OR NOT first EQUAL last)
        message(FATAL_ERROR "Изменилась точка подключения R1: ${needle}")
    endif()
    string(REPLACE "${needle}" "${replacement}" changed "${${variable}}")
    set("${variable}" "${changed}" PARENT_SCOPE)
endfunction()

list(GET memory_sources 0 memory_executor)
list(GET memory_sources 1 memory_runtime)
list(GET memory_sources 2 text_plan)
list(GET memory_sources 3 text_join)
file(READ "${memory_executor}" executor)
r1_replace(executor "ctx->resetForQuery();" "db::repair::rows::begin(*ctx);\n    ctx->resetForQuery();")
r1_replace(executor "recordModuleEvent(counters_.plan_codegen);"
    "db::repair::rows::prepare(*ctx, query->physical, *tree, *catalog_);\n        recordModuleEvent(counters_.plan_codegen);")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/execution_rowrefs.cpp" "#include \"rowref_state.h\"\n${executor}")

file(READ "${memory_runtime}" runtime)
r1_replace(runtime "std::shared_ptr<PlanPrefixService> temporary_prefix_;"
    "std::shared_ptr<PlanPrefixService> temporary_prefix_;\n    db::repair::rows::ActiveRun rowrefs_{context_,plan_,parameters_,kernels_};")
r1_replace(runtime "context_.runtime_->setMemoryPolicy(context_.config_);"
    "context_.runtime_->setMemoryPolicy(context_.config_);\n        rowrefs_.start(context_.config_.reuse_scratch_buffers?context_.plan_scratch_buffers_:temporary_);")
r1_replace(runtime "BufferView resolve(const PlanBuffer&) override;"
    "void commitRows() {rowrefs_.commit(context_.config_.reuse_scratch_buffers?context_.plan_scratch_buffers_:temporary_);}\n    BufferView resolve(const PlanBuffer&) override;")
r1_replace(runtime "switch(buffer.role) {"
    "if (db::repair::rows::isReference(buffer)) return db::repair::rows::referenceView(context_,buffer);\n    switch(buffer.role) {")
r1_replace(runtime "retainWorkspace(context,plan_identity);"
    "db::repair::rows::prepareWorkspace(context,plan_identity);\n    retainWorkspace(context,plan_identity);")
string(REGEX MATCHALL "executePlan\\(plan,backend,values\\)" calls "${runtime}")
list(LENGTH calls call_count)
if(NOT call_count EQUAL 2)
    message(FATAL_ERROR "Изменилась граница успешного executePlan")
endif()
string(REPLACE "executePlan(plan,backend,values);" "executePlan(plan,backend,values);\n    backend.commitRows();" runtime "${runtime}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/runtime_rowrefs.cpp" "#include \"rowref_state.h\"\n${runtime}")

file(READ "${CRYSTAL_ROOT}/src/db/database_instance.cpp" database)
r1_replace(database "DatabaseInstance::~DatabaseInstance() = default;"
    "DatabaseInstance::~DatabaseInstance() { db::repair::rows::detach(ctx_.get()); }")
r1_replace(database "if (ctx_->result_is_columnar_) {"
    "if (db::repair::rows::available(*ctx_)) {\n        db::repair::rows::fetch(result,*ctx_,fetch_options);\n        finalize_timing(result);\n        result.timing.model=\"repair-rowrefs-v1\";\n        return result;\n    }\n    if (ctx_->result_is_columnar_) {")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/database_rowrefs.cpp" "#include \"rowref_state.h\"\n${database}")

add_library(rowrefs_plan STATIC page_plan.cpp page_limits.cpp)
target_link_libraries(rowrefs_plan PUBLIC memory_policy)
target_include_directories(rowrefs_plan PUBLIC "${CMAKE_CURRENT_LIST_DIR}")
add_library(rowrefs_runtime STATIC rowref_state.cpp page_fetch.cpp)
target_include_directories(rowrefs_runtime SYSTEM PUBLIC ${base_includes})
target_link_libraries(rowrefs_runtime PUBLIC rowrefs_plan)
add_executable(rowrefs_query driver.cpp "${CMAKE_CURRENT_BINARY_DIR}/execution_rowrefs.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_rowrefs.cpp" "${CMAKE_CURRENT_BINARY_DIR}/database_rowrefs.cpp"
    "${text_plan}" "${text_join}")
target_include_directories(rowrefs_query SYSTEM PRIVATE ${base_includes})
target_link_libraries(rowrefs_query PRIVATE rowrefs_runtime memory_full_dump ${base_libraries})
add_executable(rowrefs_host_checks test_plan.cpp "${text_plan}" "${text_join}")
target_include_directories(rowrefs_host_checks SYSTEM PRIVATE ${base_includes})
target_link_libraries(rowrefs_host_checks PRIVATE rowrefs_plan ${base_libraries})
enable_testing()
add_test(NAME rowrefs_host_checks COMMAND rowrefs_host_checks)
set(host_objects)
foreach(source translator query_template optimizer_rules visitor)
    list(APPEND host_objects "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/core/${source}.cpp.o")
endforeach()
set(host_libraries ${host_objects}
    "${CRYSTAL_BASE_BUILD}/libphysical_execution.a" "${CRYSTAL_BASE_BUILD}/libquery_values.a"
    "${CRYSTAL_BASE_BUILD}/bench/loader/libssb_storage.a" "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a"
    "${CRYSTAL_ROOT}/deps/lib/libsqlparser.so")
add_executable(rowrefs_owner_checks test_owners.cpp rowref_state.cpp "${text_plan}" "${text_join}"
    "${CRYSTAL_ROOT}/src/core/pcuda_runtime.cpp" "${CRYSTAL_ROOT}/src/core/config.cpp"
    "${CRYSTAL_ROOT}/src/core/memory_guard.cpp"
    "${CRYSTAL_ROOT}/test/pcuda_stage3/fake_pcuda.cpp")
target_include_directories(rowrefs_owner_checks SYSTEM PRIVATE ${base_includes})
target_link_libraries(rowrefs_owner_checks PRIVATE rowrefs_plan ${host_libraries})
add_test(NAME rowrefs_owner_checks COMMAND rowrefs_owner_checks)
get_target_property(regression_sources rowrefs_query SOURCES)
list(REMOVE_ITEM regression_sources driver.cpp)
add_executable(rowrefs_fetch_checks test_fetch_gpu.cpp ${regression_sources})
target_include_directories(rowrefs_fetch_checks SYSTEM PRIVATE ${base_includes})
target_link_libraries(rowrefs_fetch_checks PRIVATE rowrefs_runtime memory_full_dump ${base_libraries})
add_executable(rowrefs_regression_cli ${regression_sources}
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/main.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/cli/meta_command_handler.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/cli/terminal_app.cpp.o")
target_include_directories(rowrefs_regression_cli SYSTEM PRIVATE ${base_includes})
target_link_libraries(rowrefs_regression_cli PRIVATE rowrefs_runtime memory_full_dump ${base_libraries})
function(r1_observe target original)
    get_target_property(sources "${original}" SOURCES)
    get_target_property(libraries "${original}" LINK_LIBRARIES)
    add_executable("${target}" ${sources} "../memory/allocation_observer.cpp")
    target_include_directories("${target}" SYSTEM PRIVATE ${base_includes})
    target_link_libraries("${target}" PRIVATE ${libraries})
    target_link_options("${target}" PRIVATE
        "-Wl,--wrap=pcudaAllocateDevice" "-Wl,--wrap=pcudaAllocateHost"
        "-Wl,--wrap=pcudaFree" "-Wl,--wrap=pcudaFreeHost")
endfunction()
r1_observe(rowrefs_observed_cli rowrefs_regression_cli)
r1_observe(rowrefs_observed_query rowrefs_query)
