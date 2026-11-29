// h2_gfmc.cpp
//
// Green's-function / diffusion Monte Carlo for the four-body H2 molecule.
// Particles: two electrons and two protons.
// Coordinates: Jacobi coordinates (r, rc, R).
//
// Compile:
//   g++ -O3 -std=c++17 -o h2_gfmc h2_gfmc.cpp
//
// Run:
//   ./h2_gfmc
//
// The demonstration parameters are chosen for a modest, reproducible run.
// For publication-quality accuracy, optimize the trial parameters with VMC
// and replace the finite-difference Laplacian by analytic derivatives.

/* The supplied code is truncated and contains extra braces, so it cannot compile. It also uses an incorrect drift-diffusion proposal and Metropolis Green’s-function ratio, uses an approximate kinetic coefficient for the electronic center-of-mass coordinate, and calculates the trial wavefunction in a way that can overflow. The version below fixes those issues and completes the missing population-control and `main` code. */

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using Vec3 = std::array<double, 3>;
using Configuration = std::array<double, 9>;

struct Parameters {
    double a = 1.00;  // electron-proton exponential parameter
    double b = 0.20;  // electron-electron Jastrow strength
    double c = 0.50;  // electron-electron Jastrow range
    double d = 0.05;  // proton-proton Jastrow strength
    double e = 0.50;  // proton-proton Jastrow range
};

constexpr double MP = 1836.15267343;  // proton mass in electron masses

// Coordinates:
// x[0:3] = r  = e1 - e2
// x[3:6] = rc = electronic CM relative to proton CM
// x[6:9] = R  = p2 - p1
struct Geometry {
    Vec3 r{}, rc{}, R{};
    Vec3 e1{}, e2{}, p1{}, p2{};

    double r12{}, R12{};
    double r1A{}, r1B{}, r2A{}, r2B{};
};

double distance(const Vec3& a, const Vec3& b) {
    double squared = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double delta = a[k] - b[k];
        squared += delta * delta;
    }
    return std::sqrt(squared);
}

Geometry make_geometry(const Configuration& x) {
    Geometry g;

    for (int k = 0; k < 3; ++k) {
        g.r[k] = x[k];
        g.rc[k] = x[3 + k];
        g.R[k] = x[6 + k];

        g.p1[k] = -0.5 * g.R[k];
        g.p2[k] =  0.5 * g.R[k];

        g.e1[k] = g.rc[k] + 0.5 * g.r[k];
        g.e2[k] = g.rc[k] - 0.5 * g.r[k];
    }

    g.r12 = distance(g.e1, g.e2);
    g.R12 = distance(g.p1, g.p2);

    g.r1A = distance(g.e1, g.p1);
    g.r1B = distance(g.e1, g.p2);
    g.r2A = distance(g.e2, g.p1);
    g.r2B = distance(g.e2, g.p2);

    return g;
}

// Returns log(Psi_T), avoiding unnecessary exponentiation.
double trial_log(const Configuration& x, const Parameters& p) {
    const Geometry g = make_geometry(x);

    const double electron_proton_sum =
        g.r1A + g.r1B + g.r2A + g.r2B;

    return -p.a * electron_proton_sum
         + p.b * g.r12 / (1.0 + p.c * g.r12)
         + p.d * g.R12 / (1.0 + p.e * g.R12);
}

double trial_psi(const Configuration& x, const Parameters& p) {
    return std::exp(trial_log(x, p));
}

// Potential energy in Hartree. Exact particle coincidences are singular.
double potential_energy(const Configuration& x) {
    const Geometry g = make_geometry(x);

    if (g.r12 == 0.0 || g.R12 == 0.0 ||
        g.r1A == 0.0 || g.r1B == 0.0 ||
        g.r2A == 0.0 || g.r2B == 0.0) {
        return std::numeric_limits<double>::infinity();
    }

    return  1.0 / g.r12
          + 1.0 / g.R12
          - 1.0 / g.r1A
          - 1.0 / g.r1B
          - 1.0 / g.r2A
          - 1.0 / g.r2B;
}

std::array<double, 9> trial_gradient(
    const Configuration& x,
    const Parameters& p,
    double h = 1.0e-4
) {
    std::array<double, 9> grad{};

    for (int k = 0; k < 9; ++k) {
        Configuration xp = x;
        Configuration xm = x;
        xp[k] += h;
        xm[k] -= h;

        grad[k] = (trial_log(xp, p) - trial_log(xm, p)) / (2.0 * h);
    }

    return grad;
}

// Laplacian of log(Psi_T), separately for r, rc, and R.
std::array<double, 3> trial_laplacian(
    const Configuration& x,
    const Parameters& p,
    double h = 1.0e-4
) {
    std::array<double, 3> lap{};
    const double center = trial_log(x, p);

    for (int block = 0; block < 3; ++block) {
        double sum = 0.0;

        for (int k = 0; k < 3; ++k) {
            const int index = 3 * block + k;
            Configuration xp = x;
            Configuration xm = x;
            xp[index] += h;
            xm[index] -= h;

            sum += trial_log(xp, p) - 2.0 * center + trial_log(xm, p);
        }

        lap[block] = sum / (h * h);
    }

    return lap;
}

// The kinetic operator is -D_block * Laplacian for each coordinate block.
std::array<double, 3> kinetic_coefficients() {
    // Reduced masses:
    // r:  mu = 1/2
    // rc: mu = 2 MP / (1 + MP)
    // R:  mu = MP/2
    return {
        1.0,
        (MP + 1.0) / (4.0 * MP),
        1.0 / MP
    };
}

double local_energy(
    const Configuration& x,
    const Parameters& p,
    double h = 1.0e-4
) {
    const auto grad = trial_gradient(x, p, h);
    const auto lap_log = trial_laplacian(x, p, h);
    const auto coeff = kinetic_coefficients();

    double kinetic = 0.0;

    for (int block = 0; block < 3; ++block) {
        double grad_squared = 0.0;

        for (int k = 0; k < 3; ++k) {
            const double g = grad[3 * block + k];
            grad_squared += g * g;
        }

        // Laplacian(Psi)/Psi = Laplacian(log(Psi)) + |grad(log(Psi))|^2
        kinetic -= coeff[block] * (lap_log[block] + grad_squared);
    }

    return kinetic + potential_energy(x);
}

std::vector<Configuration> initialize_walkers(
    int n_walkers,
    double R0,
    std::mt19937_64& rng,
    std::normal_distribution<double>& normal
) {
    std::vector<Configuration> walkers(static_cast<std::size_t>(n_walkers));

    for (auto& walker : walkers) {
        walker.fill(0.0);
        walker[8] = R0;

        for (double& coordinate : walker) {
            coordinate += 0.1 * normal(rng);
        }
    }

    return walkers;
}

struct GFMCResult {
    double energy{};
    double standard_error{};
    std::vector<double> energy_history;
};

// Systematic resampling produces exactly target descendants.
std::vector<Configuration> systematic_resample(
    const std::vector<Configuration>& walkers,
    const std::vector<double>& weights,
    int target,
    std::mt19937_64& rng
) {
    const double total_weight =
        std::accumulate(weights.begin(), weights.end(), 0.0);

    if (!(total_weight > 0.0) || !std::isfinite(total_weight)) {
        throw std::runtime_error("Invalid total walker weight.");
    }

    std::vector<Configuration> descendants;
    descendants.reserve(static_cast<std::size_t>(target));

    const double spacing = total_weight / target;
    std::uniform_real_distribution<double> uniform(0.0, spacing);
    double threshold = uniform(rng);

    std::size_t index = 0;
    double cumulative = weights[0];

    for (int j = 0; j < target; ++j, threshold += spacing) {
        while (threshold > cumulative && index + 1 < walkers.size()) {
            ++index;
            cumulative += weights[index];
        }
        descendants.push_back(walkers[index]);
    }

    return descendants;
}

GFMCResult run_gfmc(
    int n_walkers = 256,
    int n_steps = 2000,
    double dt = 0.002,
    double R0 = 1.4,
    unsigned long long seed = 20261129ULL
) {
    if (n_walkers <= 0 || n_steps <= 0 || !(dt > 0.0)) {
        throw std::invalid_argument("Walker count, step count, and dt must be positive.");
    }

    const Parameters params;
    const auto diffusion = kinetic_coefficients();

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    std::vector<Configuration> walkers =
        initialize_walkers(n_walkers, R0, rng, normal);

    double E_ref = -1.10;
    const int burn_in = n_steps / 5;

    GFMCResult result;
    result.energy_history.reserve(static_cast<std::size_t>(n_steps - burn_in));

    for (int step = 0; step < n_steps; ++step) {
        const std::size_t n = walkers.size();

        std::vector<double> log_psi_old(n);
        std::vector<std::array<double, 9>> grad_old(n);

        for (std::size_t i = 0; i < n; ++i) {
            log_psi_old[i] = trial_log(walkers[i], params);
            grad_old[i] = trial_gradient(walkers[i], params);
        }

        std::vector<Configuration> proposals(n);
        std::vector<char> accepted(n, 0);

        // Importance-sampled proposal:
        // mean shift = 2 D grad(log Psi) dt; variance = 2 D dt.
        for (std::size_t i = 0; i < n; ++i) {
            for (int k = 0; k < 9; ++k) {
                const int block = k / 3;
                const double D = diffusion[block];

                proposals[i][k] =
                    walkers[i][k]
                    + 2.0 * D * grad_old[i][k] * dt
                    + std::sqrt(2.0 * D * dt) * normal(rng);
            }
        }

        std::vector<double> local_energies(n);

        for (std::size_t i = 0; i < n; ++i) {
            const double log_psi_new = trial_log(proposals[i], params);
            const auto grad_new = trial_gradient(proposals[i], params);

            double log_green_ratio = 0.0;

            for (int k = 0; k < 9; ++k) {
                const int block = k / 3;
                const double D = diffusion[block];

                const double forward_residual =
                    proposals[i][k] - walkers[i][k]
                    - 2.0 * D * grad_old[i][k] * dt;

                const double backward_residual =
                    walkers[i][k] - proposals[i][k]
                    - 2.0 * D * grad_new[k] * dt;

                log_green_ratio +=
                    (forward_residual * forward_residual
                     - backward_residual * backward_residual)
                    / (4.0 * D * dt);
            }

            const double log_acceptance =
                2.0 * (log_psi_new - log_psi_old[i]) + log_green_ratio;

            if (std::log(uniform(rng)) < std::min(0.0, log_acceptance)) {
                walkers[i] = proposals[i];
                accepted[i] = 1;
            }

            local_energies[i] = local_energy(walkers[i], params);
        }

        // Importance weights and a stable log-sum-exp calculation.
        std::vector<double> log_weights(n);
        double max_log_weight = -std::numeric_limits<double>::infinity();

        for (std::size_t i = 0; i < n; ++i) {
            log_weights[i] = -dt * (local_energies[i] - E_ref);
            max_log_weight = std::max(max_log_weight, log_weights[i]);
        }

        std::vector<double> weights(n);
        double scaled_weight_sum = 0.0;
        double weighted_energy_sum = 0.0;

        for (std::size_t i = 0; i < n; ++i) {
            weights[i] = std::exp(log_weights[i] - max_log_weight);
            scaled_weight_sum += weights[i];
            weighted_energy_sum += weights[i] * local_energies[i];
        }

        const double energy_estimate = weighted_energy_sum / scaled_weight_sum;

        // Feedback keeps the expected population near n_walkers.
        const double log_mean_weight =
            max_log_weight + std::log(scaled_weight_sum / n);
        E_ref -= log_mean_weight / dt;

        if (step >= burn_in) {
            result.energy_history.push_back(energy_estimate);
        }

        walkers = systematic_resample(walkers, weights, n_walkers, rng);
    }

    if (result.energy_history.empty()) {
        throw std::runtime_error("No post-burn-in energy samples were collected.");
    }

    result.energy =
        std::accumulate(result.energy_history.begin(),
                        result.energy_history.end(), 0.0)
        / result.energy_history.size();

    double squared_deviation = 0.0;
    for (double energy : result.energy_history) {
        const double deviation = energy - result.energy;
        squared_deviation += deviation * deviation;
    }

    if (result.energy_history.size() > 1) {
        const double sample_variance =
            squared_deviation / (result.energy_history.size() - 1);
        result.standard_error =
            std::sqrt(sample_variance / result.energy_history.size());
    }

    return result;
}

int main() {
    try {
        const GFMCResult result = run_gfmc();

        std::cout << std::fixed << std::setprecision(8)
                  << "Energy: " << result.energy << " Hartree\n"
                  << "Naive standard error: "
                  << result.standard_error << " Hartree\n";
    } catch (const std::exception& ex) {
        std::cerr << "GFMC error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}


/* Main fixes

- Completed the truncated population-control code.
- Used the correct diffusion coefficient for each Jacobi coordinate block. The `rc` coefficient now includes the finite proton mass.
- Corrected the importance-sampled proposal and Metropolis Green’s-function ratio; both must account for the coordinate-dependent diffusion coefficients.
- Used log wavefunction values in the acceptance calculation to avoid exponentiation and overflow.
- Replaced variable-size branching with systematic resampling to maintain a fixed, valid walker population.
- Added reference-energy feedback and a weighted local-energy estimate.
- Reduced the default run size: the original defaults, combined with finite-difference derivatives, would be extremely expensive.

The reported standard error is a naive estimate from the Energy history; it does not account for autocorrelation, so it may underestimate the true uncertainty. The smaller defaults are suitable for testing, not for claiming a converged physical result. */
