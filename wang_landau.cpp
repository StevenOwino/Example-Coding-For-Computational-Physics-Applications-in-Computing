/*  Wang–Landau implementation for the 2D Square-Lattice Ising model with Periodic Boundaries. It uses the standard single-spin-flip Wang–Landau move, checks flatness over the full energy range, and prints progress so a long stage doesn’t appear frozen. If a stage hits its' attempt limit before becoming flat, it stops with an error rather than silently reducing the modification factor.

 Progress messages go to [stderr]; the final Energy, and $\ln$ g(E) columns go to [stdout]. This example uses a small 4 $\times$ Lattice, so it is practical to test. Increasing L makes the computation much more expensive. The result estimates $\ln$ g(E), up to an additive constant.

Compile and run:
g++ -O2 -std=c++17 -Wall -Wextra wang_landau.cpp -o wang_landau

./wang_landau

 */

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    constexpr int L = 4;                     // Use an even lattice size
    constexpr int N = L * L;
    constexpr int E_MIN = -2 * N;
    constexpr int E_MAX =  2 * N;
    constexpr int ENERGY_STEP = 4;
    constexpr double FLATNESS = 0.80;
    constexpr double LN_F_TOLERANCE = 1e-5;
    constexpr unsigned long long CHECK_EVERY = 10000;
    constexpr unsigned long long MAX_STAGE_ATTEMPTS = 100000000;

    static_assert(L >= 4 && L % 2 == 0,
                  "L must be even and at least 4.");

    constexpr int BINS = (E_MAX - E_MIN) / ENERGY_STEP + 1;

    auto energy_bin = [](int energy) -> int {
        if (energy < E_MIN || energy > E_MAX ||
            (energy - E_MIN) % ENERGY_STEP != 0) {
            throw std::runtime_error("Energy is outside the defined bins.");
        }
        return (energy - E_MIN) / ENERGY_STEP;
    };

    auto site_index = [](int x, int y) -> int {
        x = (x + L) % L;
        y = (y + L) % L;
        return x * L + y;
    };

    std::mt19937_64 rng(std::random_device{}());
    std::uniform_real_distribution<double> uniform01(0.0, 1.0);
    std::uniform_int_distribution<int> random_site(0, N - 1);

    // Random initial spin configuration.
    std::vector<int> spin(N);
    for (int& s : spin) {
        s = (uniform01(rng) < 0.5) ? -1 : 1;
    }

    // Count each nearest-neighbor bond once.
    auto total_energy = [&]() -> int {
        int energy = 0;
        for (int x = 0; x < L; ++x) {
            for (int y = 0; y < L; ++y) {
                const int s = spin[site_index(x, y)];
                energy -= s * spin[site_index(x + 1, y)];
                energy -= s * spin[site_index(x, y + 1)];
            }
        }
        return energy;
    };

    int energy = total_energy();
    std::vector<double> ln_g(BINS, 0.0);
    std::vector<unsigned long long> histogram(BINS, 0);

    // Initially f = e, so ln(f) = 1.
    double ln_f = 1.0;
    unsigned long long total_attempts = 0;

    while (ln_f > LN_F_TOLERANCE) {
        std::fill(histogram.begin(), histogram.end(), 0);
        unsigned long long stage_attempts = 0;
        bool flat = false;

        while (stage_attempts < MAX_STAGE_ATTEMPTS) {
            // Propose flipping one randomly selected spin.
            const int k = random_site(rng);
            const int x = k / L;
            const int y = k % L;
            const int s = spin[k];

            const int neighbor_sum =
                spin[site_index(x + 1, y)] +
                spin[site_index(x - 1, y)] +
                spin[site_index(x, y + 1)] +
                spin[site_index(x, y - 1)];

            const int proposed_energy = energy + 2 * s * neighbor_sum;
            const int old_bin = energy_bin(energy);
            const int new_bin = energy_bin(proposed_energy);

            // Wang–Landau acceptance probability:
            // min(1, g(E_old) / g(E_new)).
            const double log_acceptance = ln_g[old_bin] - ln_g[new_bin];
            const bool accept =
                (log_acceptance >= 0.0) ||
                (std::log(uniform01(rng)) < log_acceptance);

            if (accept) {
                spin[k] = -spin[k];
                energy = proposed_energy;
            }

            // Update at the energy of the resulting configuration.
            const int current_bin = energy_bin(energy);
            ln_g[current_bin] += ln_f;
            ++histogram[current_bin];

            ++stage_attempts;
            ++total_attempts;

            if (stage_attempts % CHECK_EVERY == 0) {
                unsigned long long min_count =
                    std::numeric_limits<unsigned long long>::max();
                unsigned long long sum_count = 0;
                int active_bins = 0;

                for (int i = 0; i < BINS; ++i) {
                    const int E_bin = E_MIN + ENERGY_STEP * i;

                    // These energies are inaccessible for the 4x4 lattice.
                    if (E_bin == -28 || E_bin == 28) {
                        continue;
                    }

                    min_count = std::min(min_count, histogram[i]);
                    sum_count += histogram[i];
                    ++active_bins;
                }

                const double mean_count =
                    static_cast<double>(sum_count) / active_bins;

                if (min_count > 0 &&
                    static_cast<double>(min_count) >= FLATNESS * mean_count) {
                    flat = true;
                    break;
                }

            }
        }

        if (!flat) {
            std::cerr << "Stage did not reach histogram flatness after "
                      << MAX_STAGE_ATTEMPTS
                      << " attempts. Increase MAX_STAGE_ATTEMPTS or use a "
                         "smaller lattice.\n";
            return 1;
        }

        ln_f *= 0.5;
        std::cerr << "Flat stage complete; next ln(f)="
                  << std::scientific << ln_f
                  << ", total attempts=" << total_attempts << '\n';
    }

    // ln(g(E)) is determined only up to an additive constant.
    std::cout << "# E  ln_g(E)\n";
    for (int i = 0; i < BINS; ++i) {
        const int energy_value = E_MIN + ENERGY_STEP * i;
        std::cout << energy_value << ' '
                  << std::setprecision(12) << ln_g[i] << '\n';
    }

    return 0;
}

