cmake_minimum_required(VERSION 3.20)
project(olap_memory_experiment LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Заимствуются только настройки подключения неизменённых объектов/библиотек.
# Существующая сборка HAVING не пересобирается и не перезаписывается.
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../having" "${CMAKE_CURRENT_BINARY_DIR}/support")
get_filename_component(CRYSTAL_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
add_library(memory_policy STATIC plan_policy.cpp)
target_include_directories(memory_policy PUBLIC "${CMAKE_CURRENT_LIST_DIR}" "${CRYSTAL_ROOT}/include"
                                               "${CRYSTAL_ROOT}/deps/include")
add_executable(memory_host_checks test_policy.cpp)
set(HOST_OBJECTS)
foreach(source translator query_template optimizer_rules visitor)
    list(APPEND HOST_OBJECTS "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/core/${source}.cpp.o")
endforeach()
target_link_libraries(memory_host_checks PRIVATE memory_policy ${HOST_OBJECTS}
    "${CRYSTAL_BASE_BUILD}/libphysical_execution.a" "${CRYSTAL_BASE_BUILD}/libquery_values.a"
    "${CRYSTAL_BASE_BUILD}/bench/loader/libssb_storage.a" "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a"
    "${CRYSTAL_ROOT}/deps/lib/libsqlparser.so")

function(replace_once variable needle replacement)
    string(FIND "${${variable}}" "${needle}" first)
    string(FIND "${${variable}}" "${needle}" last REVERSE)
    if(first LESS 0 OR NOT first EQUAL last)
        message(FATAL_ERROR "Изменилась точка подключения опыта: ${needle}")
    endif()
    string(REPLACE "${needle}" "${replacement}" changed "${${variable}}")
    set("${variable}" "${changed}" PARENT_SCOPE)
endfunction()

file(READ "${CRYSTAL_ROOT}/src/core/execution.cpp" executor)
replace_once(executor "recordModuleEvent(counters_.plan_codegen);"
    "db::repair::memory::applyGroupExperiment(query->physical, findAggregateNode(tree), *catalog_);\n        recordModuleEvent(counters_.plan_codegen);")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/execution_memory.cpp" "#include \"plan_policy.h\"\n${executor}")

file(READ "${CRYSTAL_ROOT}/src/core/pcuda_plan_runtime.cpp" runtime)
replace_once(runtime "const ParameterValues& parameters_;"
    "const ParameterValues& parameters_;\n    db::repair::memory::ReleaseCursor releases_{plan_, db::repair::memory::releases(db::repair::memory::selectedVariant())};")
replace_once(runtime "BufferView resolve(const PlanBuffer&) override;"
    "~PcudaplanBackend() noexcept { if (releases_.enabled()) context_.plan_scratch_buffers_.clear(); }\n    BufferView resolve(const PlanBuffer&) override;")
replace_once(runtime "auto& allocation=map[buffer.name];"
    "for (const auto& name : releases_.beforeEnsure(buffer.name)) map.erase(name);\n    auto& allocation=map[buffer.name];")
replace_once(runtime "allocation->ensureCapacity(bytes);"
    "try { allocation->ensureCapacity(bytes); }\n    catch (...) { db::repair::memory::traceFailure(buffer.name, bytes, *context_.runtime_, map); throw; }")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/plan_runtime_memory.cpp" "#include \"diagnostics.h\"\n#include \"plan_policy.h\"\n${runtime}")

# Ровно два места создания исходных row IDs; counts, offsets, bucket payload,
# group representatives, SQL values и native Text остаются исходной ширины.
file(READ "${CRYSTAL_ROOT}/src/core/text_plan.cpp" text_plan)
replace_once(text_plan "scratch(buffer, DB_TYPE_UINT64, variable(total));"
    "scratch(buffer, db::repair::memory::rowIdType(catalog.getTableMetadata(table.first).getSize(), db::repair::memory::selectedVariant()), variable(total));")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/text_plan_memory.cpp" "#include \"plan_policy.h\"\n${text_plan}")
file(READ "${CRYSTAL_ROOT}/src/core/text_plan_join.cpp" text_join)
replace_once(text_join "scratch(table.second, DB_TYPE_UINT64, variable(total));"
    "scratch(table.second, db::repair::memory::rowIdType(catalog.getTableMetadata(table.first).getSize(), db::repair::memory::selectedVariant()), variable(total));")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/text_join_memory.cpp" "#include \"plan_policy.h\"\n${text_join}")

add_executable(repair_memory_cli "${CMAKE_CURRENT_BINARY_DIR}/execution_memory.cpp"
                                 "${CMAKE_CURRENT_BINARY_DIR}/plan_runtime_memory.cpp"
                                 "${CMAKE_CURRENT_BINARY_DIR}/text_plan_memory.cpp"
                                 "${CMAKE_CURRENT_BINARY_DIR}/text_join_memory.cpp")
get_target_property(base_libraries repair_having_cli LINK_LIBRARIES)
list(REMOVE_ITEM base_libraries having_variants)
get_target_property(base_includes repair_having_cli INCLUDE_DIRECTORIES)
target_include_directories(repair_memory_cli SYSTEM PRIVATE ${base_includes})
target_include_directories(repair_memory_cli PRIVATE "${CRYSTAL_ROOT}/src/core")
target_link_libraries(repair_memory_cli PRIVATE memory_policy ${base_libraries})
get_target_property(memory_sources repair_memory_cli SOURCES)
add_executable(repair_memory_observed_cli ${memory_sources} allocation_observer.cpp)
target_include_directories(repair_memory_observed_cli SYSTEM PRIVATE ${base_includes})
target_include_directories(repair_memory_observed_cli PRIVATE "${CRYSTAL_ROOT}/src/core")
target_link_libraries(repair_memory_observed_cli PRIVATE memory_policy ${base_libraries})
target_link_options(repair_memory_observed_cli PRIVATE
    "-Wl,--wrap=pcudaAllocateDevice" "-Wl,--wrap=pcudaAllocateHost"
    "-Wl,--wrap=pcudaFree" "-Wl,--wrap=pcudaFreeHost")
add_executable(memory_ledger_checks test_ledger.cpp)
target_link_libraries(memory_ledger_checks PRIVATE memory_policy "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a")
add_executable(memory_observer_checks test_observer.cpp allocation_observer.cpp)
target_include_directories(memory_observer_checks SYSTEM PRIVATE ${base_includes})
target_link_libraries(memory_observer_checks PRIVATE memory_policy "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a")
# Прежний независимый tiny Text fixture, но с теми же опытными execution/lowering.
# Не заменяет SF10; нужен для NULL, UTF-8, MHT/OR multiplicity и ABI типов.
set(fixture_libraries ${base_libraries})
list(FILTER fixture_libraries EXCLUDE REGEX "CMakeFiles/db_cli.dir/src/(main|cli/|db/)")
add_executable(memory_text_checks "${CRYSTAL_ROOT}/test/pcuda_stage7_text/test_gpu.cpp" ${memory_sources})
target_include_directories(memory_text_checks SYSTEM PRIVATE ${base_includes})
target_include_directories(memory_text_checks PRIVATE "${CRYSTAL_ROOT}/src/core")
target_link_libraries(memory_text_checks PRIVATE memory_policy ${fixture_libraries})
add_library(memory_full_dump STATIC full_result_dump.cpp)
target_include_directories(memory_full_dump SYSTEM PUBLIC ${base_includes})
target_include_directories(memory_full_dump PUBLIC "${CMAKE_CURRENT_LIST_DIR}" "${CRYSTAL_ROOT}/include"
                                                  "${CRYSTAL_ROOT}/deps/include")
target_link_libraries(memory_full_dump PUBLIC "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a")
add_executable(memory_dump_checks test_full_dump.cpp)
target_link_libraries(memory_dump_checks PRIVATE memory_full_dump)
add_executable(memory_export_full export_full.cpp ${memory_sources}
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/db/database_instance.cpp.o")
target_include_directories(memory_export_full SYSTEM PRIVATE ${base_includes})
target_include_directories(memory_export_full PRIVATE "${CRYSTAL_ROOT}/src/core")
target_link_libraries(memory_export_full PRIVATE memory_full_dump memory_policy ${fixture_libraries})
enable_testing()
add_test(NAME memory_host_checks COMMAND memory_host_checks)
add_test(NAME memory_ledger_checks COMMAND memory_ledger_checks)
