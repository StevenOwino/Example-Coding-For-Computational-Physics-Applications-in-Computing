// quantum_chaos.cpp -- numerical experiments for the Quantum Chaos chapter.
//
// Build:  g++ -O2 -std=c++17 -o quantum_chaos quantum_chaos.cpp
//
// Usage:
//   ./quantum_chaos levels   [N=200] [samples=100] [seed=1]
//   ./quantum_chaos rotor    [K=10] [hbar=1] [kicks=400] [grid=4096] [seed=1]
//   ./quantum_chaos lyapunov [starts=20] [steps=200000] [seed=1]
//   ./quantum_chaos selftest
//
// No external libraries: eigenvalues come from Householder reduction plus
// implicit QL, and the kicked rotor uses a radix-2 FFT written here.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using cplx = std::complex<double>;
static const double PI = 3.14159265358979323846;

// ----------------------------------------------------------------------
// Eigenvalues of a real symmetric matrix (row-major, n x n).
// Householder tridiagonalization followed by the implicit QL algorithm.
// The input matrix is destroyed. Returns the eigenvalues in ascending order.
// ----------------------------------------------------------------------
static std::vector<double> sym_eigenvalues(std::vector<double> a, int n) {
    auto A = [&](int i, int j) -> double& { return a[(size_t)i * n + j]; };
    std::vector<double> d(n, 0.0), e(n, 0.0);

    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::fabs(A(i, k));
            if (scale == 0.0) {
                e[i] = A(i, l);
            } else {
                for (int k = 0; k <= l; ++k) {
                    A(i, k) /= scale;
                    h += A(i, k) * A(i, k);
                }
                double f = A(i, l);
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                A(i, l) = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) g += A(j, k) * A(i, k);
                    for (int k = j + 1; k <= l; ++k) g += A(k, j) * A(i, k);
                    e[j] = g / h;
                    f += e[j] * A(i, j);
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = A(i, j);
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int k = 0; k <= j; ++k)
                        A(j, k) -= (f * e[k] + g * A(i, k));
                }
            }
        } else {
            e[i] = A(i, l);
        }
    }
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) d[i] = A(i, i);

    // implicit QL on the tridiagonal matrix (d = diagonal, e = off-diagonal)
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; ++l) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= 1e-15 * dd) break;
            }
            if (m != l) {
                if (iter++ == 100) throw std::runtime_error("QL: too many iterations");
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
    std::sort(d.begin(), d.end());
    return d;
}

// ----------------------------------------------------------------------
// Random matrix levels
// ----------------------------------------------------------------------
static double semicircle_cdf(double x) {            // semicircle law on [-1,1]
    return 0.5 + (x * std::sqrt(1.0 - x * x) + std::asin(x)) / PI;
}

// Spacings of unfolded levels from the central part |E/R| < window.
// GOE: h = (a + a^T)/2, a_ij ~ N(0,1)           -> edge R = sqrt(2N)
// GUE: h = (a + a^dagger)/2, a = x + iy, x,y ~ N(0,1) -> edge R = 2 sqrt(N)
static std::vector<double> matrix_spacings(const std::string& kind, int n, int samples,
                                           double window, std::mt19937_64& rng) {
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<double> out;
    for (int s = 0; s < samples; ++s) {
        std::vector<double> levels;
        double radius;
        if (kind == "GOE") {
            std::vector<double> a((size_t)n * n);
            for (auto& v : a) v = gauss(rng);
            std::vector<double> h((size_t)n * n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    h[(size_t)i * n + j] = 0.5 * (a[(size_t)i * n + j] + a[(size_t)j * n + i]);
            levels = sym_eigenvalues(std::move(h), n);
            radius = std::sqrt(2.0 * n);
        } else {  // GUE via the real symmetric 2n x 2n embedding [[A,-B],[B,A]]
            std::vector<double> xr((size_t)n * n), xi((size_t)n * n);
            for (auto& v : xr) v = gauss(rng);
            for (auto& v : xi) v = gauss(rng);
            int m = 2 * n;
            std::vector<double> big((size_t)m * m);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) {
                    double re = 0.5 * (xr[(size_t)i * n + j] + xr[(size_t)j * n + i]);
                    double im = 0.5 * (xi[(size_t)i * n + j] - xi[(size_t)j * n + i]);
                    big[(size_t)i * m + j] = re;               // A
                    big[(size_t)i * m + (j + n)] = -im;        // -B
                    big[(size_t)(i + n) * m + j] = im;         // B
                    big[(size_t)(i + n) * m + (j + n)] = re;   // A
                }
            std::vector<double> all = sym_eigenvalues(std::move(big), m);
            levels.reserve(n);
            for (int k = 0; k < m; k += 2) levels.push_back(all[k]);  // each level is doubled
            radius = 2.0 * std::sqrt((double)n);
        }
        std::vector<double> u;
        for (double e : levels) {
            double x = e / radius;
            if (std::fabs(x) < window) u.push_back(n * semicircle_cdf(x));
        }
        for (size_t k = 1; k < u.size(); ++k) out.push_back(u[k] - u[k - 1]);
    }
    return out;
}

static std::vector<double> poisson_spacings(size_t count, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<double> s(count);
    for (auto& v : s) v = -std::log(1.0 - uni(rng));
    return s;
}

static double wigner_goe(double s) { return 0.5 * PI * s * std::exp(-0.25 * PI * s * s); }
static double wigner_gue(double s) {
    return (32.0 / (PI * PI)) * s * s * std::exp(-4.0 * s * s / PI);
}

struct Stats { double mean, m2, small; };
static Stats moments(std::vector<double> s) {
    double mean = 0;
    for (double v : s) mean += v;
    mean /= (double)s.size();
    for (double& v : s) v /= mean;                     // enforce <s> = 1
    double m2 = 0;
    size_t small = 0;
    for (double v : s) { m2 += v * v; if (v < 0.2) ++small; }
    return {mean, m2 / (double)s.size(), (double)small / (double)s.size()};
}

static std::vector<double> histogram(std::vector<double> s, int bins, double smax) {
    double mean = 0;
    for (double v : s) mean += v;
    mean /= (double)s.size();
    std::vector<double> h(bins, 0.0);
    double w = smax / bins;
    for (double v : s) {
        int b = (int)(v / mean / w);
        if (b >= 0 && b < bins) h[b] += 1.0;
    }
    for (double& x : h) x /= ((double)s.size() * w);
    return h;
}

static int run_levels(int n, int samples, unsigned long long seed) {
    std::mt19937_64 rng(seed);
    auto goe = matrix_spacings("GOE", n, samples, 0.5, rng);
    auto gue = matrix_spacings("GUE", n, samples, 0.5, rng);
    auto poi = poisson_spacings(goe.size(), rng);

    std::printf("N=%d, samples=%d, spacings: GOE %zu, GUE %zu, Poisson %zu\n\n", n, samples,
                goe.size(), gue.size(), poi.size());
    const Stats sg = moments(goe), su = moments(gue), sp = moments(poi);
    std::printf("%-8s %9s %9s\n", "", "<s^2>", "P(s<0.2)");
    std::printf("%-8s %9.3f %9.3f\n", "GOE", sg.m2, sg.small);
    std::printf("%-8s %9.3f %9.3f\n", "GUE", su.m2, su.small);
    std::printf("%-8s %9.3f %9.3f\n", "Poisson", sp.m2, sp.small);
    std::printf("surmise  GOE %.3f (4/pi)   GUE %.3f (3pi/8)   Poisson 2.000\n\n", 4.0 / PI,
                3.0 * PI / 8.0);

    const int bins = 12;
    const double smax = 3.0, w = smax / bins;
    auto hg = histogram(goe, bins, smax), hu = histogram(gue, bins, smax),
         hp = histogram(poi, bins, smax);
    std::printf("%6s | %8s %8s | %8s %8s | %8s %8s\n", "s", "Poisson", "exp(-s)", "GOE",
                "surmise", "GUE", "surmise");
    for (int b = 0; b < bins; ++b) {
        double s = (b + 0.5) * w;
        std::printf("%6.3f | %8.3f %8.3f | %8.3f %8.3f | %8.3f %8.3f\n", s, hp[b], std::exp(-s),
                    hg[b], wigner_goe(s), hu[b], wigner_gue(s));
    }
    return 0;
}

// ----------------------------------------------------------------------
// FFT (iterative radix-2, in place, unnormalized). sign=-1 forward, +1 inverse.
// ----------------------------------------------------------------------
static void fft(std::vector<cplx>& x, int sign) {
    const size_t n = x.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = sign * 2.0 * PI / (double)len;
        cplx wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            cplx w(1.0, 0.0);
            for (size_t k = 0; k < len / 2; ++k) {
                cplx u = x[i + k], v = x[i + k + len / 2] * w;
                x[i + k] = u + v;
                x[i + k + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

// ----------------------------------------------------------------------
// Kicked rotor: H = p^2/2 + K cos(theta) sum_j delta(t-j),  p = -i hbar d/dtheta
// ----------------------------------------------------------------------
static int run_rotor(double K, double hbar, int kicks, int M, unsigned long long seed) {
    if (M < 8 || (M & (M - 1))) { std::fprintf(stderr, "grid must be a power of 2\n"); return 1; }
    std::vector<cplx> kick(M), free_(M), psi(M, cplx(1.0 / std::sqrt((double)M), 0.0));
    std::vector<double> n2(M);
    for (int j = 0; j < M; ++j) {
        double th = 2.0 * PI * j / M;
        kick[j] = std::exp(cplx(0.0, -K * std::cos(th) / hbar));
        int n = (j < M / 2) ? j : j - M;                 // momentum quantum number
        n2[j] = (double)n * n;
        free_[j] = std::exp(cplx(0.0, -hbar * n2[j] / 2.0));
    }
    const double norm = 1.0 / std::sqrt((double)M);
    std::vector<double> q(kicks + 1, 0.0), c(kicks + 1, 0.0);
    for (int t = 1; t <= kicks; ++t) {
        for (int j = 0; j < M; ++j) psi[j] *= kick[j];
        fft(psi, -1);
        for (int j = 0; j < M; ++j) psi[j] *= norm * free_[j];   // now in momentum space
        double p2 = 0.0;
        for (int j = 0; j < M; ++j) p2 += n2[j] * std::norm(psi[j]);
        q[t] = hbar * hbar * p2;
        fft(psi, +1);
        for (int j = 0; j < M; ++j) psi[j] *= norm;              // back to theta space
    }
    // classical standard map, random initial angles, p = 0
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 2.0 * PI);
    const int traj = 20000;
    std::vector<double> th(traj), p(traj, 0.0);
    for (auto& v : th) v = uni(rng);
    for (int t = 1; t <= kicks; ++t) {
        double acc = 0.0;
        for (int i = 0; i < traj; ++i) {
            p[i] += K * std::sin(th[i]);
            th[i] = std::fmod(th[i] + p[i], 2.0 * PI);
            acc += p[i] * p[i];
        }
        c[t] = acc / traj;
    }
    std::printf("K=%.3g hbar=%.3g grid=%d  (localization estimate l ~ K^2/(2 hbar^2) = %.1f)\n\n",
                K, hbar, M, K * K / (2.0 * hbar * hbar));
    std::printf("%6s %12s %12s %12s\n", "kick", "quantum", "classical", "(K^2/2) t");
    for (int t : {1, 5, 10, 25, 50, 100, 200, 400, 800, 1600}) {
        if (t > kicks) break;
        std::printf("%6d %12.1f %12.1f %12.1f\n", t, q[t], c[t], 0.5 * K * K * t);
    }
    return 0;
}

// ----------------------------------------------------------------------
// Lyapunov exponent of the standard map by tangent-vector iteration
// ----------------------------------------------------------------------
static double lyapunov_standard_map(double K, double th, double p, long steps) {
    double dth = 1.0, dp = 0.0, sum = 0.0;
    for (long i = 0; i < steps; ++i) {
        double ck = K * std::cos(th);
        double ndp = dp + ck * dth;           // p' = p + K sin(theta)
        double ndth = dth + ndp;              // theta' = theta + p'
        dp = ndp; dth = ndth;
        p += K * std::sin(th);
        th = std::fmod(th + p, 2.0 * PI);
        double nrm = std::hypot(dth, dp);
        sum += std::log(nrm);
        dth /= nrm; dp /= nrm;
    }
    return sum / (double)steps;
}

static int run_lyapunov(int starts, long steps, unsigned long long seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 2.0 * PI);
    std::printf("Standard map, mean over %d random starts, %ld iterations each\n\n", starts, steps);
    std::printf("%8s %12s %12s\n", "K", "lambda", "ln(K/2)");
    for (double K : {0.5, 0.9716, 1.5, 3.0, 5.0, 10.0, 20.0}) {
        double acc = 0.0;
        for (int s = 0; s < starts; ++s)
            acc += lyapunov_standard_map(K, uni(rng), uni(rng), steps);
        double lnk = (K > 2.0) ? std::log(K / 2.0) : 0.0;
        if (K > 2.0) std::printf("%8.4f %12.4f %12.4f\n", K, acc / starts, lnk);
        else         std::printf("%8.4f %12.4f %12s\n", K, acc / starts, "-");
    }
    return 0;
}

// ----------------------------------------------------------------------
// Self test: trace identities for the eigenvalue solver
// ----------------------------------------------------------------------
static int run_selftest() {
    const int n = 40;
    std::vector<double> a((size_t)n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double v = std::sin(1.0 + 0.7 * i * j) + 0.1 * (i - j);
            a[(size_t)i * n + j] = a[(size_t)j * n + i] = v;
        }
    double tr = 0.0, fro = 0.0;
    for (int i = 0; i < n; ++i) tr += a[(size_t)i * n + i];
    for (double v : a) fro += v * v;
    auto ev = sym_eigenvalues(a, n);
    double s1 = 0.0, s2 = 0.0;
    for (double x : ev) { s1 += x; s2 += x * x; }
    std::printf("trace: %.10f vs %.10f\n", tr, s1);
    std::printf("Frobenius^2: %.10f vs %.10f\n", fro, s2);
    std::printf("lowest/highest eigenvalue: %.10f %.10f\n", ev.front(), ev.back());
    bool ok = std::fabs(tr - s1) < 1e-9 && std::fabs(fro - s2) < 1e-8;

    std::vector<cplx> x(16);                         // FFT: inverse(forward(x)) = 16 x
    for (size_t i = 0; i < x.size(); ++i) x[i] = cplx(std::sin(0.3 * i), std::cos(1.1 * i));
    auto y = x;
    fft(y, -1);
    fft(y, +1);
    double err = 0.0;
    for (size_t i = 0; i < x.size(); ++i) err = std::max(err, std::abs(y[i] / 16.0 - x[i]));
    std::printf("FFT round-trip error: %.2e\n", err);
    ok = ok && err < 1e-12;
    std::printf("%s\n", ok ? "selftest OK" : "selftest FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "usage: %s levels [N samples seed] | rotor [K hbar kicks grid seed] | "
            "lyapunov [starts steps seed] | selftest\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    auto arg = [&](int i, double def) { return (argc > i) ? std::atof(argv[i]) : def; };
    try {
        if (mode == "levels")
            return run_levels((int)arg(2, 200), (int)arg(3, 100), (unsigned long long)arg(4, 1));
        if (mode == "rotor")
            return run_rotor(arg(2, 10.0), arg(3, 1.0), (int)arg(4, 400), (int)arg(5, 4096),
                             (unsigned long long)arg(6, 1));
        if (mode == "lyapunov")
            return run_lyapunov((int)arg(2, 20), (long)arg(3, 200000), (unsigned long long)arg(4, 1));
        if (mode == "selftest") return run_selftest();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 2;
    }
    std::fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
    return 1;
}
