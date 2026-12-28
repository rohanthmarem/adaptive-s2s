#include "kernels.hpp"
#include "single_op.hpp"
#include <iostream>
#include <iterator>
#include <libproc.h>
#include <memory>
#include <sstream>
#include <sys/proc_info.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

namespace k1 {
using u64 = uint64_t;
constexpr int repeats = 64;
constexpr int mirror_count = 2;
constexpr int warmups = 4;
constexpr std::array<const char*, 4> names{"stock", "packed", "blas", "candidate"};

int feature(const char* key) {
    int value = 0;
    size_t n = sizeof(value);
    return !sysctlbyname(key, &value, &n, nullptr, 0) && n == sizeof(value) ? value : -1;
}

u64 clock_ns(clockid_t which) {
    timespec ts{};
    if (clock_gettime(which, &ts)) throw std::runtime_error("clock_unavailable");
    return static_cast<u64>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

struct Time {
    u64 wall, cpu, thread;
};

template<typename F>
Time measure(F&& f) {
    auto thread = clock_ns(CLOCK_THREAD_CPUTIME_ID);
    auto cpu = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    auto wall = clock_ns(CLOCK_MONOTONIC_RAW);
    f();
    wall = clock_ns(CLOCK_MONOTONIC_RAW) - wall;
    cpu = clock_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu;
    thread = clock_ns(CLOCK_THREAD_CPUTIME_ID) - thread;
    return {wall, cpu, thread};
}

std::ostream& operator<<(std::ostream& out, const Time& t) {
    return out << t.wall << ' ' << t.cpu << ' ' << t.thread;
}

struct Threads {
    int total = 0, running = 0;
    void inspect() {
        struct proc_taskinfo info{};
        require(proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &info, sizeof(info)) == sizeof(info), "proc_taskinfo");
        total = std::max(total, info.pti_threadnum);
        running = std::max(running, info.pti_numrunning);
        require(info.pti_threadnum > 0 && info.pti_numrunning <= 1, "thread_activity");
        require(BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED, "blas_threading");
    }
};

void probe() {
    int sme = feature("hw.optional.arm.FEAT_SME");
    int sme2 = feature("hw.optional.arm.FEAT_SME2");
    int neon = feature("hw.optional.arm.FEAT_DotProd");
    std::cout << "cpu " << sme << ' ' << sme2 << ' ' << neon << std::endl;
    require(sme == 1 && neon == 1, "cpu_features");
    size_t width = streaming_bytes();
    require(width == 64, "streaming_width");
    require(BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0, "blas_single_thread_rejected");
    require(std::fegetround() == FE_TONEAREST, "fp_rounding");
    std::array<uint8_t, 64> left{};
    std::array<uint8_t, 256> right{};
    std::array<uint32_t, 1024> out{};
    for (size_t k = 0; k < left.size(); ++k) left[k] = 250 - 3 * k;
    for (size_t k = 0; k < right.size(); ++k) right[k] = k;
    outer_product(left.data(), right.data(), out.data(), 16, 64, 4);
    for (size_t i = 0; i < 16; ++i) {
        for (size_t j = 0; j < 64; ++j) {
            uint32_t dot = 0;
            for (size_t t = 0; t < 4; ++t) dot += left[4 * i + t] * right[4 * j + t];
            require(out[i * 64 + j] == dot, "umopa_probe");
        }
    }
    std::cout << "probe " << width << ' ' << out.size() << std::endl;
}

struct Comparison {
    Shape s;
    Weights w;
    std::array<Input, 2> inputs;
    std::array<Answer, 2> expected;
    std::unique_ptr<Session> stock, packed;
    std::unique_ptr<BlasPanels> blas;
    std::unique_ptr<BytePanels> candidate;
    std::array<Time, 4> setup{}, first{};
    Threads threads;

    Comparison(const Runtime& rt, Shape shape, int variant, uint32_t seed, bool reverse) :
            s(shape), w(s, seed, variant),
            inputs{Input(s, seed + 1, variant, false), Input(s, seed + 1, variant, true)},
            expected{oracle(w, inputs[0].a), oracle(w, inputs[1].a)} {
        Session quantizer(rt, fixture(w, true), s, inputs, false, true);
        for (int i = 0; i < 2; ++i) {
            quantizer.run(i);
            exact_input(quantizer.dql, inputs[i].a);
            Quantized simd(s.m * s.k);
            quantize_neon(inputs[i].x, simd);
            exact_input(simd, inputs[i].a);
        }
        if (variant == 0 && s.m * s.k >= 4) {
            require(inputs[0].a.scale != inputs[1].a.scale && inputs[0].a.q != inputs[1].a.q, "suffix_sensitivity");
        }
        auto graph = fixture(w, false);
        for (int j = 0; j < 4; ++j) {
            int arm = reverse ? 3 - j : j;
            setup[arm] = measure([&]() {
                switch (arm) {
                    case 0: stock = std::make_unique<Session>(rt, graph, s, inputs, false); break;
                    case 1: packed = std::make_unique<Session>(rt, graph, s, inputs, true); break;
                    case 2: blas = std::make_unique<BlasPanels>(w); break;
                    case 3: candidate = std::make_unique<BytePanels>(w); break;
                }
            });
            first[arm] = measure([&]() { execute(arm, 0, false); });
            check(arm, 0, false);
            for (int index : {0, 1}) {
                execute(arm, index, true);
                check(arm, index, true);
            }
        }
        for (int i : {0, 1}) {
            candidate->run(inputs[i], true, true);
            check(3, i, true);
        }
        threads.inspect();
    }

    void execute(int arm, int sample, bool record) {
        switch (arm) {
            case 0: stock->run(sample); break;
            case 1: packed->run(sample); break;
            case 2: blas->run(inputs[sample], record); break;
            case 3: candidate->run(inputs[sample], record); break;
        }
    }

    void check(int arm, int i, bool record) const {
        auto& ref = expected[i];
        if (arm < 2) {
            exact(arm ? packed->value : stock->value, ref.value, names[arm]);
        } else {
            const Corrections& c = arm == 2 ? static_cast<const Corrections&>(*blas)
                                           : static_cast<const Corrections&>(*candidate);
            if (s.dynamic) exact_input(c.scratch, inputs[i].a);
            if (record) exact(c.answer.sums, ref.sums, std::string(names[arm]) + "_int32");
            exact(c.answer.value, ref.value, names[arm]);
        }
    }

    void time(int pass, int id) {
        constexpr int order[4][4] = {{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}};
        std::array<std::array<Time, repeats>, 4> times{};
        u64 start_cpu = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
        u64 start_thread = clock_ns(CLOCK_THREAD_CPUTIME_ID);
        for (int r = -warmups; r < repeats; ++r) {
            int round = r + warmups;
            int i = (round / 4 + round) % 2;
            for (int k = 0; k < 4; ++k) {
                int arm = order[round % 4][pass ? 3 - k : k];
                int batch = s.k == 4 ? 32 : 1;
                Time elapsed = measure([&]() {
                    for (int call = 0; call < batch; ++call) execute(arm, i, false);
                });
                elapsed.wall /= batch;
                elapsed.cpu /= batch;
                elapsed.thread /= batch;
                if (r >= 0) times[arm][r] = elapsed;
                check(arm, i, false);
            }
            if (round % 8 == 0) threads.inspect();
        }
        u64 cpu = clock_ns(CLOCK_PROCESS_CPUTIME_ID) - start_cpu;
        u64 thread = clock_ns(CLOCK_THREAD_CPUTIME_ID) - start_thread;
        require(thread > 0 && cpu > 0 && cpu <= thread + thread / 50 + 100000, "extra_cpu");
        std::cout << "activity " << pass << ' ' << id << ' ' << cpu << ' ' << thread << ' '
                  << threads.total << ' ' << threads.running << ' ' << candidate->packed_bytes()
                  << ' ' << blas->packed_bytes() << '\n';
        for (int arm = 0; arm < 4; ++arm) {
            std::cout << "arm " << pass << ' ' << id << ' ' << names[arm] << ' ' << setup[arm] << ' ' << first[arm];
            for (auto& sample : times[arm]) std::cout << ' ' << sample;
            std::cout << '\n';
        }
        std::cout.flush();
    }
};

void boundaries(const Runtime& rt) {
    constexpr Shape shapes[] = {
        {1, 3, 1, true, false, true}, {15, 63, 63, false, true, false},
        {16, 1023, 64, true, true, true}, {17, 1024, 65, false, false, true},
        {31, 1025, 127, true, false, false}, {33, 3073, 129, false, true, true},
        {1, 32768, 5, true, false, true}
    };
    size_t examples = 0, integer_entries = 0, bytes = 0;
    for (size_t k = 0; k < std::size(shapes); ++k) {
        for (int kind = 0; kind <= 9; ++kind) {
            Shape s = shapes[k];
            std::cout << "boundary " << k << ' ' << kind << std::endl;
            Comparison check(rt, s, kind, 10517 + 17 * k + kind, false);
            examples += 2;
            integer_entries += 2 * s.m * s.n;
            bytes += 2 * s.m * s.k;
        }
    }
    std::cout << "boundaries " << examples << ' ' << integer_entries << ' ' << bytes << std::endl;
}

std::vector<Shape> read_shapes(int argc, char** argv) {
    std::vector<Shape> shapes;
    for (int i = 2; i < argc; ++i) {
        Shape s{};
        std::istringstream line(argv[i]);
        line >> s.m >> s.k >> s.n >> s.dynamic >> s.channels >> s.bias;
        require(!line.fail() && line.eof() && s.m <= 128 && s.k <= 3072 && s.n <= 32768 &&
                s.k * s.n <= 640 * 32768, "invalid_shape");
        shapes.push_back(s);
    }
    require(shapes.size() == 27, "shape_count");
    return shapes;
}
}

int main(int argc, char** argv) {
    using namespace k1;
    try {
        auto shapes = read_shapes(argc, argv);
        probe();
        std::unique_ptr<Runtime> runtime;
        auto load = measure([&]() { runtime = std::make_unique<Runtime>(argv[1]); });
        std::cout << "ort " << runtime->version << ' ' << load << std::endl;
        boundaries(*runtime);
        for (size_t j = 0; j < shapes.size(); ++j) {
            std::cout << "validate " << j << std::endl;
            Comparison check(*runtime, shapes[j], 0, 7001001 + j, false);
        }
        std::cout << "validated " << shapes.size() << std::endl;
        for (int pass = 0; pass < mirror_count; ++pass) {
            for (size_t j = 0; j < shapes.size(); ++j) {
                size_t id = pass ? shapes.size() - j - 1 : j;
                std::cout << "start " << pass << ' ' << id << std::endl;
                Comparison trial(*runtime, shapes[id], 0, 7001001 + id, pass != 0);
                trial.time(pass, id);
            }
        }
        std::cout << "completed" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
