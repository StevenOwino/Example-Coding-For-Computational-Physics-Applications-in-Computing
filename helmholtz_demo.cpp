// helmholtz_demo.cpp -- Helmholtz free energy of a periodic 1D Ising ring.
// H = -J sum_i s_i s_{i+1}, s_i = +-1, N sites, units J = k_B = 1.
// Build: g++ -O2 -std=c++17 -o helmholtz_demo helmholtz_demo.cpp
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <vector>

static const int N = 12;
static std::vector<double> energies;                 // E of every configuration

static void enumerate_states() {
    energies.assign(1u << N, 0.0);
    for (unsigned c = 0; c < (1u << N); ++c) {
        double e = 0.0;
        for (int i = 0; i < N; ++i) {
            int a = (c >> i) & 1 ? 1 : -1;
            int b = (c >> ((i + 1) % N)) & 1 ? 1 : -1;
            e -= a * b;                              // J = 1
        }
        energies[c] = e;
    }
}

// Exact sums over all 2^N states at temperature T.
struct Thermo { double F, U; };
static Thermo exact(double T) {
    double beta = 1.0 / T, Z = 0.0, E = 0.0;
    for (double e : energies) {
        double w = std::exp(-beta * e);
        Z += w;
        E += e * w;
    }
    return {-T * std::log(Z), E / Z};
}

// Transfer-matrix result for the periodic chain: Z = (2 cosh b)^N + (2 sinh b)^N.
static double F_transfer(double T) {
    double b = 1.0 / T;
    double Z = std::pow(2.0 * std::cosh(b), N) + std::pow(2.0 * std::sinh(b), N);
    return -T * std::log(Z);
}

// Thermodynamic integration: beta F(beta) = -N ln 2 + integral_0^beta U(b') db'.
static double F_integration(double T, int steps = 4000) {
    double beta = 1.0 / T, h = beta / steps, sum = 0.0;
    double u_prev = 0.0;                             // U(beta = 0) = 0 for this model
    for (int k = 1; k <= steps; ++k) {
        double u = exact(1.0 / (k * h)).U;
        sum += 0.5 * h * (u_prev + u);
        u_prev = u;
    }
    return (-N * std::log(2.0) + sum) * T;
}

int main() {
    enumerate_states();
    std::printf("1D Ising ring, N = %d, J = k_B = 1\n\n", N);
    std::printf("%5s %10s %10s %10s %9s %9s %12s\n", "T", "F(enum)", "F(transf)", "F(integr)",
                "S=(U-F)/T", "S=-dF/dT", "F/N");
    for (double T : {0.5, 1.0, 2.0, 5.0}) {
        Thermo t = exact(T);
        double S1 = (t.U - t.F) / T;
        double dT = 1e-4;
        double S2 = -(exact(T + dT).F - exact(T - dT).F) / (2.0 * dT);
        std::printf("%5.2f %10.5f %10.5f %10.5f %9.5f %9.5f %12.5f\n", T, t.F, F_transfer(T),
                    F_integration(T), S1, S2, t.F / N);
    }
    std::printf("\nHigh-T limit: S -> N ln 2 = %.5f\n", N * std::log(2.0));
    return 0;
}
