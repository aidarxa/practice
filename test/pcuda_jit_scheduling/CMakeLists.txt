cmake_minimum_required(VERSION 3.20)
project(pcuda_jit_scheduling_checks LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(CRYSTAL_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
add_subdirectory("${CRYSTAL_ROOT}/test/olap_repair_analysis/integration" integration)
# The existing observer forwards public PCUDA allocation/free calls unchanged.
# This extra diagnostic checkpoint runs after the real DatabaseInstance has
# completed fetch (or unwound); it is never used for performance comparisons.
target_sources(integrated_observed_cli PRIVATE query_checkpoint.cpp)
set(QUERY_ENTRY "_ZN2db16DatabaseInstance12executeQueryERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKNS_17QueryFetchOptionsE")
target_link_options(integrated_observed_cli PRIVATE "-Wl,--wrap=${QUERY_ENTRY}")
