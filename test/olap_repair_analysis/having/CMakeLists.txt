cmake_minimum_required(VERSION 3.20)
project(olap_having_experiment LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Самостоятельная сборка. Корневой CMake и исходная сборка не изменяются.
get_filename_component(CRYSTAL_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(CRYSTAL_BASE_BUILD "${CRYSTAL_ROOT}/build/pcuda-release" CACHE PATH "Существующая неизменяемая сборка")
set(ACPP_ROOT "" CACHE PATH "Корень установленного AdaptiveCpp")
find_path(PCUDA_INCLUDE AdaptiveCpp/pcuda/pcuda_runtime.hpp HINTS "${ACPP_ROOT}/include"
          PATH_SUFFIXES AdaptiveCpp REQUIRED)
find_library(ACPP_RUNTIME acpp-rt HINTS "${ACPP_ROOT}/lib" REQUIRED)
find_library(ACPP_COMMON acpp-common HINTS "${ACPP_ROOT}/lib" REQUIRED)

add_library(having_variants STATIC variants.cpp)
target_include_directories(having_variants PUBLIC "${CMAKE_CURRENT_LIST_DIR}" "${CRYSTAL_ROOT}/include"
                                                  "${CRYSTAL_ROOT}/deps/include")

set(HOST_OBJECTS)
foreach(source translator query_template optimizer_rules visitor)
    set(object "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/core/${source}.cpp.o")
    if(NOT EXISTS "${object}")
        message(FATAL_ERROR "Нет неизменённого объекта ${object}")
    endif()
    list(APPEND HOST_OBJECTS "${object}")
endforeach()
set(HOST_LIBRARIES
    "${CRYSTAL_BASE_BUILD}/libphysical_execution.a"
    "${CRYSTAL_BASE_BUILD}/libquery_values.a"
    "${CRYSTAL_BASE_BUILD}/bench/loader/libssb_storage.a"
    "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a"
    "${CRYSTAL_ROOT}/deps/lib/libsqlparser.so")

add_executable(having_host_checks test_variants.cpp)
target_link_libraries(having_host_checks PRIVATE having_variants ${HOST_OBJECTS} ${HOST_LIBRARIES})

# Копируется только обычный C++ исполнителя. Вставка находится после получения
# исходного физического плана, до определения имён/проверок/сборки GPU-модулей.
# Поэтому изменённый код штатно получает новое имя, а не скрывается под старым.
file(READ "${CRYSTAL_ROOT}/src/core/execution.cpp" EXECUTION_SOURCE)
set(ANCHOR "recordModuleEvent(counters_.plan_codegen);")
string(FIND "${EXECUTION_SOURCE}" "${ANCHOR}" FIRST_MATCH)
string(FIND "${EXECUTION_SOURCE}" "${ANCHOR}" LAST_MATCH REVERSE)
if(FIRST_MATCH LESS 0 OR NOT FIRST_MATCH EQUAL LAST_MATCH)
    message(FATAL_ERROR "Точка подключения опыта изменилась: требуется отдельная проверка")
endif()
string(REPLACE "${ANCHOR}"
    "db::repair::applyHavingExperiment(query->physical, *tree, *catalog_);\n        ${ANCHOR}"
    EXPERIMENT_SOURCE "${EXECUTION_SOURCE}")
set(EXPERIMENT_CPP "${CMAKE_CURRENT_BINARY_DIR}/execution_experiment.cpp")
file(WRITE "${EXPERIMENT_CPP}" "#include \"variants.h\"\n${EXPERIMENT_SOURCE}")

set(CLI_OBJECTS
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/main.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/cli/meta_command_handler.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/cli/terminal_app.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/core/config.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/db/database_instance.cpp.o")
set(EXPERIMENT_LIBRARIES having_variants ${HOST_OBJECTS}
    "${CRYSTAL_BASE_BUILD}/libcli_startup_timing.a"
    "${CRYSTAL_BASE_BUILD}/libphysical_execution.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_plan_runtime.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_services.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_text_fetch.a"
    "${CRYSTAL_ROOT}/deps/lib/liblinenoise.a"
    "${CRYSTAL_ROOT}/deps/lib/libsqlparser.so" ${CMAKE_DL_LIBS}
    "${CRYSTAL_BASE_BUILD}/libpcuda_plan_services.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_modules.a" ${HOST_LIBRARIES}
    "${CRYSTAL_BASE_BUILD}/libpcuda_scan.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_runtime.a"
    "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a"
    "${ACPP_RUNTIME}" "${ACPP_COMMON}" ${CMAKE_DL_LIBS})
foreach(target repair_having_cli having_gpu_checks)
    if(target STREQUAL "repair_having_cli")
        add_executable(${target} "${EXPERIMENT_CPP}")
        target_link_libraries(${target} PRIVATE ${CLI_OBJECTS})
    else()
        add_executable(${target} test_gpu.cpp "${EXPERIMENT_CPP}")
    endif()
    target_include_directories(${target} SYSTEM PRIVATE "${PCUDA_INCLUDE}" "${PCUDA_INCLUDE}/AdaptiveCpp")
    target_link_libraries(${target} PRIVATE ${EXPERIMENT_LIBRARIES})
endforeach()

add_executable(materializer_index_probe probe_indices.cpp)
target_include_directories(materializer_index_probe PRIVATE "${CRYSTAL_ROOT}/include"
                                                          "${CRYSTAL_ROOT}/deps/include")
target_include_directories(materializer_index_probe SYSTEM PRIVATE "${PCUDA_INCLUDE}" "${PCUDA_INCLUDE}/AdaptiveCpp")
target_link_libraries(materializer_index_probe PRIVATE
    "${CRYSTAL_BASE_BUILD}/libpcuda_modules.a"
    "${CRYSTAL_BASE_BUILD}/libphysical_execution.a"
    "${CRYSTAL_BASE_BUILD}/libquery_values.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_runtime.a"
    "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a"
    "${ACPP_RUNTIME}" "${ACPP_COMMON}" ${CMAKE_DL_LIBS})
enable_testing()
add_test(NAME having_host_checks COMMAND having_host_checks)
