// Native POSIX client observer. No database or query implementation is linked.
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <poll.h>
#include <pty.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>
#include <utility>
#include <vector>
#ifdef __linux__
#include <sys/prctl.h>
#endif

namespace client_output {
using Clock = std::chrono::steady_clock;

[[noreturn]] void systemError(const char* operation) {
    throw std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}

class Fd {
public:
    explicit Fd(int value = -1) : value_(value) {}
    ~Fd() { if (value_ >= 0) ::close(value_); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    int get() const { return value_; }
    void reset(int value = -1) {
        if (value_ >= 0) ::close(value_);
        value_ = value;
    }
    int release() { const int result = value_; value_ = -1; return result; }
private:
    int value_;
};

std::string load(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open input: " + path);
    std::ostringstream data;
    data << input.rdbuf();
    if (input.bad()) throw std::runtime_error("Cannot read input: " + path);
    return data.str();
}

uint64_t number(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected unsigned integer");
    size_t consumed = 0;
    const auto result = std::stoull(text, &consumed);
    if (consumed != text.size()) throw std::runtime_error("Invalid integer suffix");
    return result;
}

struct Request {
    uint64_t index;
    uint64_t timeout_ms;
    std::string sql;
};

std::vector<Request> requests(const std::string& path) {
    std::istringstream input(load(path));
    std::vector<Request> result;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? first : line.find('\t', first + 1);
        if (first == std::string::npos || second == std::string::npos)
            throw std::runtime_error("Plan needs index, timeout_ms and SQL path");
        Request request{number(line.substr(0, first)),
                        number(line.substr(first + 1, second - first - 1)),
                        load(line.substr(second + 1))};
        if (request.index != result.size() || request.timeout_ms == 0 || request.timeout_ms > 3600000)
            throw std::runtime_error("Invalid plan order/deadline");
        if (request.sql.empty() || request.sql.size() > 8 * 1024 * 1024 || request.sql.back() != '\n')
            throw std::runtime_error("SQL must be nonempty, bounded, and newline terminated");
        result.push_back(std::move(request));
    }
    if (result.empty()) throw std::runtime_error("Empty request plan");
    return result;
}

class Output {
public:
    explicit Output(const std::string& path)
        : fd_(::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644)) {
        if (fd_.get() < 0) systemError("Exclusive output open");
    }
    void write(const char* data, size_t size) {
        if (size > std::numeric_limits<uint64_t>::max() - bytes_)
            throw std::overflow_error("Output byte counter overflow");
        const size_t total = size;
        while (size) {
            const auto count = ::write(fd_.get(), data, size);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) systemError("Output write");
            data += count;
            size -= static_cast<size_t>(count);
        }
        bytes_ += total;
    }
    void write(const std::string& text) { write(text.data(), text.size()); }
    uint64_t bytes() const { return bytes_; }
    void close() {
        const auto descriptor = fd_.release();
        if (descriptor >= 0 && ::close(descriptor) < 0) systemError("Output close");
    }
private:
    Fd fd_;
    uint64_t bytes_ = 0;
};

class Child {
public:
    explicit Child(std::vector<std::string> command) {
        int master = -1, slave = -1;
        winsize size{};
        size.ws_row = 40;
        size.ws_col = 160;
        if (::openpty(&master, &slave, nullptr, nullptr, &size) < 0) systemError("openpty");
        master_.reset(master);
        Fd slave_owner(slave);
        termios settings{};
        if (::tcgetattr(slave, &settings) < 0) systemError("tcgetattr");
        settings.c_lflag &= static_cast<tcflag_t>(~ECHO);
        settings.c_oflag &= static_cast<tcflag_t>(~OPOST);
        if (::tcsetattr(slave, TCSANOW, &settings) < 0) systemError("tcsetattr");
        std::vector<char*> argv;
        for (auto& word : command) argv.push_back(word.data());
        argv.push_back(nullptr);
        const auto parent = ::getpid();
        pid_ = ::fork();
        if (pid_ < 0) systemError("fork");
        if (pid_ == 0) {
#ifdef __linux__
            if (::prctl(PR_SET_PDEATHSIG, SIGTERM) < 0 || ::getppid() != parent) ::_exit(125);
#else
            (void)parent;
#endif
            ::close(master_.get());
            if (::setsid() < 0 || ::ioctl(slave, TIOCSCTTY, 0) < 0) ::_exit(125);
            for (int target = 0; target < 3; ++target)
                if (::dup2(slave, target) < 0) ::_exit(125);
            if (slave > 2) ::close(slave);
            ::execvp(argv[0], argv.data());
            ::_exit(127);
        }
        const auto flags = ::fcntl(master_.get(), F_GETFL);
        if (flags < 0 || ::fcntl(master_.get(), F_SETFL, flags | O_NONBLOCK) < 0) {
            stop();
            systemError("Nonblocking PTY");
        }
    }
    ~Child() { stop(); }
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;
    int fd() const { return master_.get(); }
    pid_t pid() const { return pid_; }
private:
    void stop() noexcept {
        if (pid_ > 0) {
            int status = 0;
            auto state = ::waitpid(pid_, &status, WNOHANG);
            if (state == 0) {
                ::kill(-pid_, SIGTERM);
                const auto deadline = Clock::now() + std::chrono::seconds(5);
                do {
                    ::poll(nullptr, 0, 10);
                    state = ::waitpid(pid_, &status, WNOHANG);
                } while (state == 0 && Clock::now() < deadline);
                if (state == 0) {
                    ::kill(-pid_, SIGKILL);
                    while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
                }
            }
            pid_ = -1;
        }
        master_.reset();
    }
    pid_t pid_ = -1;
    Fd master_;
};

class Deadline : public std::runtime_error {
public:
    Deadline() : std::runtime_error("Client output deadline exceeded") {}
};

int pollTimeout(Clock::time_point deadline) {
    const auto now = Clock::now();
    if (now >= deadline) throw Deadline();
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count() + 1;
    return static_cast<int>(std::min<int64_t>(remaining, std::numeric_limits<int>::max()));
}

void exchange(int fd, const std::string& input, const std::string& marker,
              Output& output, Clock::time_point deadline) {
    size_t sent = 0;
    std::string tail;
    std::array<char, 65536> buffer{};
    while (true) {
        pollfd event{fd, static_cast<short>(POLLIN | (sent < input.size() ? POLLOUT : 0)), 0};
        const auto ready = ::poll(&event, 1, pollTimeout(deadline));
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0) systemError("Client poll");
        if (!ready) continue;
        if (event.revents & POLLOUT) {
            const auto count = ::write(fd, input.data() + sent, input.size() - sent);
            if (count > 0) sent += static_cast<size_t>(count);
            else if (count < 0 && errno != EAGAIN && errno != EINTR) systemError("Client input");
        }
        if (event.revents & (POLLIN | POLLHUP | POLLERR)) {
            const auto count = ::read(fd, buffer.data(), buffer.size());
            if (count < 0 && (errno == EAGAIN || errno == EINTR)) continue;
            if (count <= 0) throw std::runtime_error("Client exited before complete output/ready marker");
            output.write(buffer.data(), static_cast<size_t>(count));
            tail.append(buffer.data(), static_cast<size_t>(count));
            const auto found = tail.find(marker);
            if (found != std::string::npos) {
                if (sent != input.size() || found + marker.size() != tail.size())
                    throw std::runtime_error("Unexpected ready marker boundary");
                if (Clock::now() >= deadline) throw Deadline();
                return;
            }
            if (tail.size() >= marker.size()) tail.erase(0, tail.size() - marker.size() + 1);
        }
        if (event.revents & POLLNVAL) throw std::runtime_error("Invalid client descriptor");
    }
}

std::string escaped(const std::string& text) {
    std::ostringstream output;
    for (const unsigned char value : text) {
        if (value == '"' || value == '\\') output << '\\' << static_cast<char>(value);
        else if (value < 32) output << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(value) << std::dec;
        else output << static_cast<char>(value);
    }
    return output.str();
}

int64_t nanoseconds(Clock::time_point value) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
}

double milliseconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void measure(const std::string& directory, const std::string& marker,
             const std::vector<Request>& plan, std::vector<std::string> command,
             const std::string& metric) {
    Output events(directory + "/client-events.jsonl");
    const auto startup_begin = Clock::now();
    Child child(std::move(command));
    Output startup(directory + "/client-startup.raw");
    exchange(child.fd(), "", marker, startup, startup_begin + std::chrono::seconds(120));
    startup.close();
    const auto startup_end = Clock::now();
    {
        std::ostringstream line;
        line << std::setprecision(17) << "{\"event\":\"ready\",\"client_pid\":" << child.pid()
             << ",\"client_ready_ms\":" << milliseconds(startup_begin, startup_end)
             << ",\"metric\":\"" << metric << "\"}\n";
        events.write(line.str());
    }
    for (const auto& request : plan) {
        const auto name = "response-" + std::to_string(request.index) + ".raw";
        Output response(directory + "/" + name);
        const auto begin = Clock::now();
        try {
            exchange(child.fd(), request.sql, marker, response, begin + std::chrono::milliseconds(request.timeout_ms));
            response.close();
            const auto end = Clock::now();
            std::ostringstream line;
            line << std::setprecision(17) << "{\"event\":\"request\",\"index\":" << request.index
                 << ",\"complete\":true,\"" << metric << "\":" << milliseconds(begin, end)
                 << ",\"begin_ns\":" << nanoseconds(begin) << ",\"end_ns\":" << nanoseconds(end)
                 << ",\"output_bytes\":" << response.bytes() << ",\"response_file\":\"" << name << "\"}\n";
            events.write(line.str());
        } catch (const std::exception& error) {
            std::ostringstream line;
            line << "{\"event\":\"request\",\"index\":" << request.index
                 << ",\"complete\":false,\"" << metric << "\":null,\"error\":\""
                 << escaped(error.what()) << "\",\"output_bytes\":" << response.bytes() << "}\n";
            events.write(line.str());
            throw;
        }
    }
}
} // namespace client_output

int main(int argc, char** argv) {
    try {
        std::signal(SIGPIPE, SIG_IGN);
        std::string directory, plan_path, marker_path;
        std::string metric = "client_full_output_ms";
        std::vector<std::string> command;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--") {
                for (++i; i < argc; ++i) command.emplace_back(argv[i]);
                break;
            }
            if (i + 1 == argc) throw std::runtime_error("Missing option value");
            if (key == "--out") directory = argv[++i];
            else if (key == "--plan") plan_path = argv[++i];
            else if (key == "--marker") marker_path = argv[++i];
            else if (key == "--metric") metric = argv[++i];
            else throw std::runtime_error("Unknown observer option");
        }
        if (directory.empty() || plan_path.empty() || marker_path.empty() || command.empty())
            throw std::runtime_error("Need --out DIR --plan TSV --marker FILE [--metric NAME] -- CLIENT ARGS");
        if (metric != "client_full_output_ms" && metric != "client_display_ms")
            throw std::runtime_error("Unsupported metric name");
        const auto marker = client_output::load(marker_path);
        if (marker.empty() || marker.size() > 4096) throw std::runtime_error("Invalid marker length");
        client_output::measure(directory, marker, client_output::requests(plan_path), std::move(command), metric);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "client_output_timer: " << error.what() << '\n';
        return 1;
    }
}
