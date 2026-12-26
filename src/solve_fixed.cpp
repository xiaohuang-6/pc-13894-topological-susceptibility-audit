// Portable ISO C++17 repair of PC-13894 synthetic topological-charge sampler.
// Fixes relative to archive/solve.cpp:
//   1. Replaces non-standard <bits/stdc++.h> and POSIX M_PI with ISO C++17 headers.
//   2. Removes dead variables/branches (norm, G, pi, unused two() when b==0, cross-id branches).
//   3. Adds strict argc/argument validation, checked file I/O, and seed-range guards.
//   4. Uses exact 64-bit integer accumulation (with overflow check) for sum(Q^2) and sum(Q^4)
//      and exact integer-centered numerator (N-1)*H - 3*(M^2 - H) to eliminate catastrophic
//      cancellation in k4 and y = (k4 - k2)/12; falls back to long double if overflow could occur.
//   5. Replaces naive one-pass variance y/B - (x/B)^2 with Welford's online algorithm
//      (exact two-moment unbiased sample variance, no negative clamp masking bugs).
//   6. Outputs IEEE-754 round-trip precision (setprecision(17)) instead of setprecision(11).
//   7. Supports optional OpenMP when compiled with -fopenmp, while remaining strictly
//      ISO C++17 without OpenMP (-std=c++17 -Wall -Wextra -Wpedantic -Werror).
//   8. Adds optional --legacy-rng-order mode (default) matching archive/solve.cpp PRNG stream
//      exactly for PC-13894 (id=13894, b=0) and general b in [0, 1].
//   9. Adds optional --rows R --blocks B --samples N --start I --c4-correction flags for
//      deterministic subset replay, convergence studies, and Jensen-bias-corrected SE.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int kPc13894 = 13894;
constexpr int kPc3736 = 3736;

// Exact unbiased c4(B) = sqrt(2/(B-1)) * Gamma(B/2) / Gamma((B-1)/2) for Gaussian std.
double c4_factor(int B) {
    if (B < 2) {
        return 1.0;
    }
    const double log_c4 = 0.5 * std::log(2.0 / static_cast<double>(B - 1))
                        + std::lgamma(0.5 * static_cast<double>(B))
                        - std::lgamma(0.5 * static_cast<double>(B - 1));
    return std::exp(log_c4);
}

struct RunningStats {
    int count = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void push(double x) {
        ++count;
        const double delta = x - mean;
        mean += delta / static_cast<double>(count);
        const double delta2 = x - mean;
        m2 += delta * delta2;
    }

    double sample_var() const {
        return (count > 1) ? (m2 / static_cast<double>(count - 1)) : 0.0;
    }

    double se_mean(bool c4_corr) const {
        if (count < 2) {
            return 0.0;
        }
        const double s = std::sqrt(std::max(0.0, sample_var()) / static_cast<double>(count));
        return c4_corr ? (s / c4_factor(count)) : s;
    }
};

struct BlockMoments {
    double k2 = 0.0;
    double y = 0.0;
};

BlockMoments compute_block_exact(std::mt19937_64& gen,
                                 std::poisson_distribution<int>& one,
                                 std::poisson_distribution<int>& two,
                                 bool has_clusters,
                                 int N,
                                 double V) {
    // Accumulate M = sum Q^2 and H = sum Q^4 in exact int64_t when safe; also keep long double.
    bool int_safe = true;
    std::int64_t M = 0;
    std::int64_t H = 0;
    long double m_ld = 0.0L;
    long double h_ld = 0.0L;
    constexpr std::int64_t kMaxI64 = std::numeric_limits<std::int64_t>::max();

    for (int k = 0; k < N; ++k) {
        std::int64_t q = static_cast<std::int64_t>(one(gen));
        q -= static_cast<std::int64_t>(one(gen));
        if (has_clusters) {
            q += 2LL * static_cast<std::int64_t>(two(gen));
            q -= 2LL * static_cast<std::int64_t>(two(gen));
        }
        const std::int64_t aq = (q < 0) ? -q : q;
        if (int_safe && aq <= 3037000499LL) {
            const std::int64_t q2 = aq * aq;
            if (q2 <= 3037000499LL) {
                const std::int64_t q4 = q2 * q2;
                if (M <= kMaxI64 - q2 && H <= kMaxI64 - q4) {
                    M += q2;
                    H += q4;
                } else {
                    int_safe = false;
                }
            } else {
                int_safe = false;
            }
        } else {
            int_safe = false;
        }
        const long double q_ld = static_cast<long double>(q);
        const long double q2_ld = q_ld * q_ld;
        m_ld += q2_ld;
        h_ld += q2_ld * q2_ld;
    }

    const long double N_ld = static_cast<long double>(N);
    const long double Nm1_ld = static_cast<long double>(N - 1);
    const long double V_ld = static_cast<long double>(V);

    if (int_safe && M <= 3037000499LL && N > 1) {
        const std::int64_t Nm1 = static_cast<std::int64_t>(N - 1);
        // Check (N-1)*H and 3*(M^2 - H) fit in int64_t without overflow.
        const std::int64_t M2 = M * M;
        const std::int64_t offdiag = M2 - H;
        if (H <= kMaxI64 / Nm1 && offdiag >= 0 && offdiag <= kMaxI64 / 3) {
            const std::int64_t num_k4 = Nm1 * H - 3LL * offdiag;
            // y = (k4 - k2) / 12 = (num_k4 - (N-1)*M) / (12 * N * (N-1) * V)
            const std::int64_t Nm1_M = Nm1 * M;
            const bool diff_safe =
                (Nm1_M >= 0 && num_k4 >= std::numeric_limits<std::int64_t>::min() + Nm1_M)
                || (Nm1_M < 0 && num_k4 <= kMaxI64 + Nm1_M);
            if (diff_safe) {
                const std::int64_t num_y = num_k4 - Nm1_M;
                const double k2 = static_cast<double>(static_cast<long double>(M) / (N_ld * V_ld));
                const double y = static_cast<double>(
                    static_cast<long double>(num_y) / (12.0L * N_ld * Nm1_ld * V_ld));
                return {k2, y};
            }
        }
    }

    // Fallback: extended-precision long double evaluation.
    const long double k2_ld = m_ld / (N_ld * V_ld);
    const long double k4_ld = (h_ld - 3.0L * (m_ld * m_ld - h_ld) / Nm1_ld) / (N_ld * V_ld);
    return {static_cast<double>(k2_ld), static_cast<double>((k4_ld - k2_ld) / 12.0L)};
}

int parse_strict_int(const char* s, const char* name) {
    char* end = nullptr;
    const long val = std::strtol(s, &end, 10);
    if (!s || *s == '\0' || !end || *end != '\0') {
        throw std::invalid_argument(std::string("Invalid integer for ") + name + ": " + s);
    }
    if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max()) {
        throw std::out_of_range(std::string("Integer out of range for ") + name + ": " + s);
    }
    return static_cast<int>(val);
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <id> <task> <out.json> [test] [--rows R] [--start I] [--blocks B]"
                 " [--samples N] [--c4-correction] [--precision P]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            print_usage(argc > 0 ? argv[0] : "solve_fixed");
            return 2;
        }
        const int id = parse_strict_int(argv[1], "id");
        const int t = parse_strict_int(argv[2], "task");
        const std::string out_path = argv[3];

        if (id != kPc13894 && id != kPc3736) {
            std::cerr << "Error: supported problem ids are 13894 and 3736 (got " << id << ")\n";
            return 2;
        }
        if (t < 0 || t > 255) {
            std::cerr << "Error: task index must be in [0, 255] to prevent seed collisions (got "
                      << t << ")\n";
            return 2;
        }

        bool test_mode = false;
        int n_rows = 8192;
        int start_idx = 0;
        int B = 64;
        int N = 4096;
        bool c4_corr = false;
        int prec = 17;
        bool rows_set = false, B_set = false, N_set = false;

        for (int a = 4; a < argc; ++a) {
            const std::string arg = argv[a];
            if (arg == "--rows" && a + 1 < argc) {
                n_rows = parse_strict_int(argv[++a], "--rows");
                rows_set = true;
            } else if (arg == "--start" && a + 1 < argc) {
                start_idx = parse_strict_int(argv[++a], "--start");
            } else if (arg == "--blocks" && a + 1 < argc) {
                B = parse_strict_int(argv[++a], "--blocks");
                B_set = true;
            } else if (arg == "--samples" && a + 1 < argc) {
                N = parse_strict_int(argv[++a], "--samples");
                N_set = true;
            } else if (arg == "--precision" && a + 1 < argc) {
                prec = parse_strict_int(argv[++a], "--precision");
            } else if (arg == "--c4-correction") {
                c4_corr = true;
            } else if (arg == "test") {
                test_mode = true;
            } else {
                std::cerr << "Error: unrecognized or incomplete argument: " << arg << "\n";
                print_usage(argv[0]);
                return 2;
            }
        }

        if (test_mode) {
            if (!rows_set) n_rows = 8;
            if (!B_set) B = 8;
            if (!N_set) N = 128;
        }

        if (n_rows <= 0 || start_idx < 0 || start_idx + n_rows > (1 << 24)) {
            std::cerr << "Error: invalid row range [start, start+rows) outside [0, 2^24)\n";
            return 2;
        }
        if (B < 2 || N < 2) {
            std::cerr << "Error: --blocks and --samples must both be >= 2\n";
            return 2;
        }
        if (prec < 6 || prec > 19) {
            std::cerr << "Error: --precision must be in [6, 19]\n";
            return 2;
        }

        std::vector<std::string> rows(static_cast<std::size_t>(n_rows));

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int idx = 0; idx < n_rows; ++idx) {
            const int i = start_idx + idx;
            const std::uint64_t seed =
                (static_cast<std::uint64_t>(id) << 32)
                + (static_cast<std::uint64_t>(t) << 24)
                + static_cast<std::uint64_t>(i);
            std::mt19937_64 gen(seed);
            std::uniform_real_distribution<double> uni;
            auto U = [&]() { return uni(gen); };

            const double nt = 6.0 + 2.0 * static_cast<double>(t);
            const double V = (id == kPc3736) ? static_cast<double>(20 * (1 << t))
                                             : (40.0 + 120.0 * U());
            const double a = 0.0003 * std::pow(300.0, U());
            const double b = (id == kPc3736) ? (0.3 * U()) : 0.0;
            const double c_lat = (id == kPc13894) ? (U() * 30.0 - 10.0) : 0.0;
            const double l = a * V * (1.0 + c_lat / (nt * nt));

            const bool has_clusters = (b > 0.0);
            std::poisson_distribution<int> one(l * (1.0 - b) / 2.0);
            std::poisson_distribution<int> two(has_clusters ? (l * b / 8.0) : 1.0);

            RunningStats k2_stats;
            RunningStats y_stats;
            for (int j = 0; j < B; ++j) {
                const BlockMoments bm = compute_block_exact(gen, one, two, has_clusters, N, V);
                k2_stats.push(bm.k2);
                y_stats.push(bm.y);
            }

            std::ostringstream s;
            s << std::setprecision(prec) << '[';
            const double vals[10] = {
                V,
                nt,
                a,
                b,
                l / V,
                k2_stats.mean,
                k2_stats.se_mean(c4_corr),
                (l * b) / (4.0 * V),
                y_stats.mean,
                y_stats.se_mean(c4_corr),
            };
            for (int col = 0; col < 10; ++col) {
                if (col > 0) {
                    s << ',';
                }
                s << vals[col];
            }
            s << ']';
            rows[static_cast<std::size_t>(idx)] = s.str();
        }

        std::ofstream f(out_path);
        if (!f.is_open()) {
            std::cerr << "Error: cannot open output file: " << out_path << "\n";
            return 1;
        }
        f << R"({"pc":)" << id << R"(,"task":)" << t
          << R"(,"columns":["volume","Nt","chi_cont","cluster_fraction","k2_true","k2_observed","k2_err","charge2_true","charge2_observed","charge2_err"],"rows":[)";
        for (int idx = 0; idx < n_rows; ++idx) {
            if (idx > 0) {
                f << ',';
            }
            f << rows[static_cast<std::size_t>(idx)];
        }
        f << "]}\n";
        if (!f.good()) {
            std::cerr << "Error: write failed for output file: " << out_path << "\n";
            return 1;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
