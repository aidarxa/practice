cmake_minimum_required(VERSION 3.20)
project(olap_integrated_checks LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(CRYSTAL_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(CRYSTAL_BASE_BUILD "" CACHE PATH "Новая основная сборка с H1+M1/RID32")
set(ACPP_ROOT "" CACHE PATH "Установленный AdaptiveCpp")
find_path(PCUDA_INCLUDE AdaptiveCpp/pcuda/pcuda_runtime.hpp HINTS "${ACPP_ROOT}/include"
          PATH_SUFFIXES AdaptiveCpp REQUIRED)
find_library(ACPP_RUNTIME acpp-rt HINTS "${ACPP_ROOT}/lib" REQUIRED)
find_library(ACPP_COMMON acpp-common HINTS "${ACPP_ROOT}/lib" REQUIRED)
set(ENGINE_OBJECTS)
foreach(source execution config translator query_template optimizer_rules visitor)
    set(object "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/core/${source}.cpp.o")
    if(NOT EXISTS "${object}")
        message(FATAL_ERROR "Сначала собрать основной движок: ${object}")
    endif()
    list(APPEND ENGINE_OBJECTS "${object}")
endforeach()
set(ENGINE_LIBRARIES ${ENGINE_OBJECTS}
    "${CRYSTAL_BASE_BUILD}/libphysical_execution.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_plan_runtime.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_services.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_text_fetch.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_plan_services.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_modules.a"
    "${CRYSTAL_BASE_BUILD}/libphysical_execution.a"
    "${CRYSTAL_BASE_BUILD}/libquery_values.a"
    "${CRYSTAL_BASE_BUILD}/bench/loader/libssb_storage.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_scan.a"
    "${CRYSTAL_BASE_BUILD}/libpcuda_runtime.a"
    "${CRYSTAL_BASE_BUILD}/libchecked_sizes.a"
    "${CRYSTAL_ROOT}/deps/lib/libsqlparser.so"
    "${ACPP_RUNTIME}" "${ACPP_COMMON}" ${CMAKE_DL_LIBS})
add_executable(integrated_having "../having/test_gpu.cpp")
add_executable(integrated_lifetime test_lifetime_gpu.cpp)
add_executable(integrated_export "../memory/export_full.cpp" "../memory/full_result_dump.cpp"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/db/database_instance.cpp.o")
add_executable(integrated_observed_cli "../memory/allocation_observer.cpp"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/main.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/cli/meta_command_handler.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/cli/terminal_app.cpp.o"
    "${CRYSTAL_BASE_BUILD}/CMakeFiles/db_cli.dir/src/db/database_instance.cpp.o")
target_link_libraries(integrated_observed_cli PRIVATE
    "${CRYSTAL_BASE_BUILD}/libcli_startup_timing.a" "${CRYSTAL_ROOT}/deps/lib/liblinenoise.a")
target_link_options(integrated_observed_cli PRIVATE
    "-Wl,--wrap=pcudaAllocateDevice" "-Wl,--wrap=pcudaAllocateHost"
    "-Wl,--wrap=pcudaFree" "-Wl,--wrap=pcudaFreeHost")
foreach(target integrated_having integrated_lifetime integrated_export integrated_observed_cli)
    target_include_directories(${target} PRIVATE "${CRYSTAL_ROOT}/include" "${CRYSTAL_ROOT}/deps/include")
    target_include_directories(${target} SYSTEM PRIVATE "${PCUDA_INCLUDE}" "${PCUDA_INCLUDE}/AdaptiveCpp")
    target_link_libraries(${target} PRIVATE ${ENGINE_LIBRARIES})
    target_compile_options(${target} PRIVATE -UNDEBUG)
endforeach()
