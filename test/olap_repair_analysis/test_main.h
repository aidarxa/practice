#pragma once
/** @file @brief Общая оболочка проверок; без assert, таймеров или GPU-операций. */
#include <initializer_list>
#include <iostream>
#include <string_view>

namespace db::repair::tests {
inline int run(std::initializer_list<void(*)()> checks, std::string_view message) {
    try {
        for (const auto check : checks) check();
        std::cout << message << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
}
