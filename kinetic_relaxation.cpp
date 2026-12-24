// kinetic_relaxation.cpp -- relaxation of a homogeneous dilute gas by random binary collisions.
// Each collision picks a random pair, keeps the centre-of-mass velocity V and the speed g of the
// relative velocity, and gives the relative velocity a new isotropic direction. Momentum and
// energy are conserved exactly. Units: <v_x^2> = 1 at equilibrium.
// Build: g++ -O2 -std=c++17 -o kinetic_relaxation kinetic_relaxation.cpp
// Run:   ./kinetic_relaxation 0    (isotropic uniform cube start)
//        ./kinetic_relaxation 1    (beam start, v_x = +-sqrt(3), v_y = v_z = 0)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    const int mode = (argc > 1) ? std::atoi(argv[1]) : 0;
    const int N = 100000;
    const double pi = 3.14159265358979323846;
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<double> vx(N), vy(N), vz(N);
    for (int i = 0; i < N; ++i) {
        if (mode == 0) {                                   // uniform in a cube, variance 1 per axis
            vx[i] = std::sqrt(3.0) * (2 * U(rng) - 1);
            vy[i] = std::sqrt(3.0) * (2 * U(rng) - 1);
            vz[i] = std::sqrt(3.0) * (2 * U(rng) - 1);
        } else {                                           // two opposed beams along x
            vx[i] = (U(rng) < 0.5 ? -1.0 : 1.0) * std::sqrt(3.0);
            vy[i] = vz[i] = 0.0;
        }
    }
    auto report = [&](double c) {
        double m2 = 0, m4 = 0, e = 0;
        for (int i = 0; i < N; ++i) {
            double x2 = vx[i] * vx[i];
            m2 += x2; m4 += x2 * x2;
            e += x2 + vy[i] * vy[i] + vz[i] * vz[i];
        }
        m2 /= N; m4 /= N; e /= N;
        const int bins = 120; const double w = 0.1;       // histogram of v_x on [-6, 6]
        std::vector<int> h(bins, 0);
        for (int i = 0; i < N; ++i) {
            int b = (int)std::floor((vx[i] + 6.0) / w);
            if (b >= 0 && b < bins) ++h[b];
        }
        double S = 0;                                      // S_x = -int f ln f dv
        for (int b = 0; b < bins; ++b)
            if (h[b]) { double p = (double)h[b] / N; S -= p * std::log(p / w); }
        std::printf("%6.2f  %9.5f  %9.5f  %8.4f  %8.5f\n", c, e, m2, m4 / (m2 * m2), S);
    };
    std::printf("mode %d, N = %d.  Maxwellian limits: <v^2>=3, <v_x^2>=1, kurtosis=3, S_x=%.5f\n",
                mode, N, 0.5 * std::log(2 * pi * std::exp(1.0)));
    std::printf("%6s  %9s  %9s  %8s  %8s\n", "c", "<v^2>", "<vx^2>", "kurt", "S_x");
    report(0.0);
    long pairs = 0;
    for (double target : {0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0}) {
        const long goal = (long)(target * N / 2.0);        // c = 2 * pairs / N
        for (; pairs < goal; ++pairs) {
            int i = (int)(U(rng) * N), j = (int)(U(rng) * N);
            if (i == j) continue;
            double Vx = 0.5 * (vx[i] + vx[j]), Vy = 0.5 * (vy[i] + vy[j]), Vz = 0.5 * (vz[i] + vz[j]);
            double gx = vx[i] - vx[j], gy = vy[i] - vy[j], gz = vz[i] - vz[j];
            double g = std::sqrt(gx * gx + gy * gy + gz * gz);
            double ct = 2 * U(rng) - 1, st = std::sqrt(1 - ct * ct), ph = 2 * pi * U(rng);
            double wx = st * std::cos(ph), wy = st * std::sin(ph), wz = ct;
            vx[i] = Vx + 0.5 * g * wx; vx[j] = Vx - 0.5 * g * wx;
            vy[i] = Vy + 0.5 * g * wy; vy[j] = Vy - 0.5 * g * wy;
            vz[i] = Vz + 0.5 * g * wz; vz[j] = Vz - 0.5 * g * wz;
        }
        report(target);
    }
    return 0;
}
