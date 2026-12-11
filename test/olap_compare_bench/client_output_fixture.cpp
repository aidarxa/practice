#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <unistd.h>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string marker = argv[1], mode = argv[2];
    if (mode == "startup") std::this_thread::sleep_for(std::chrono::milliseconds(400));
    auto ready = [&] {
        if (mode == "split") {
            for (const char value : marker) {
                std::cout << value << std::flush;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        } else std::cout << marker << std::flush;
    };
    ready();
    std::string line, sql;
    unsigned counter = 0;
    while (std::getline(std::cin, line)) {
        sql += line;
        if (line.empty() || line.back() != ';') continue;
        ++counter;
        std::cout << "PID:" << ::getpid() << " COUNT:" << counter << '\n' << std::flush;
        if (sql == "abort;") {
            std::cout << "partial\n" << std::flush;
            std::_Exit(3);
        }
        if (sql == "hang;") while (true) ::pause();
        if (sql == "large;") {
            const std::string block(65536, 'x');
            for (int i = 0; i < 64; ++i) std::cout << block;
            std::cout << "\nLAST-LARGE-ROW\n" << std::flush;
        } else if (sql == "preview;") {
            std::cout << "--- Result ---\n";
            for (int i = 0; i < 1000; ++i) std::cout << "0\n";
            std::cout << "Rows returned: 60000000\nRows shown: 1000\n--- End ---\n";
        } else if (sql == "slow;") {
            std::cout << "FIRST\n" << std::flush;
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            std::cout << "LAST-SLOW-ROW\n" << std::flush;
        } else if (sql == "error;") {
            std::cerr << "QUERY_ERROR\n" << std::flush;
        } else {
            std::cout << "170019\t  exact Text  \n" << std::flush;
        }
        sql.clear();
        ready();
    }
}
