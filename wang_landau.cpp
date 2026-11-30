
/* c++ and GNU-Plot of the histogram flatness in Wang_Landau Algorithm

Below is a compact, complete **C++ implementation** of Wang–Landau sampling for the 2D Ising model, with histogram-flatness output suitable for **Gnuplot**. The usual flatness test is $\min_E H(E)\ge p\langle H\rangle$, with $p=0.8$–$0.9$; when it passes, one sets $H(E)=0$ and reduces the modification factor by $f\leftarrow\sqrt f$, equivalently $\ln f\leftarrow\ln f/2$.

   C++ program

Save as `wang_landau.cpp`.

   cpp

 wang_landau.cpp
 Wang-Landau sampling for the 2D Ising model.
 Outputs: histogram H(E), log density of states ln g(E), and flatness data. */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

class WangLandau2DIsing {
public:
    WangLandau2DIsing(int latticeSize, double flatnessThreshold,
                      double initialLogF, double minimumLogF)
        : L(latticeSize),
          N(checkedSiteCount(latticeSize)),
          flatness(flatnessThreshold),
          log_f(initialLogF),
          log_f_min(minimumLogF),
          rng(std::random_device{}()),
          uniform01(0.0, 1.0),
          site(0, latticeSize - 1) {
        if (!(flatness > 0.0 && flatness <= 1.0)) {
            throw std::invalid_argument("Flatness must be in (0, 1].");
        }
        if (!(log_f > 0.0) || !(log_f_min > 0.0) ||
            log_f_min > log_f) {
            throw std::invalid_argument(
                "Log modification factors must be positive, "
                "and the minimum must not exceed the initial value.");
        }

        spins.assign(N, 1);
        energy = initialEnergy();
        buildEnergyBins();

        hist.assign(nBins, 0.0);
        logDOS.assign(nBins, 0.0);
    }

    void run(long long sweepsPerCheck) {
        if (sweepsPerCheck <= 0) {
            throw std::invalid_argument("Sweeps per check must be positive.");
        }

        std::ofstream histFile("histogram.dat");
        std::ofstream dosFile("log_dos.dat");
        std::ofstream flatFile("flatness.dat");

        if (!histFile || !dosFile || !flatFile) {
            throw std::runtime_error("Could not open one or more output files.");
        }

        histFile << "# iteration bin_index energy histogram\n";
        dosFile << "# bin_index energy log_density_of_states\n";
        flatFile << "# iteration log_f min_hist mean_hist flatness_ratio is_flat\n";

        long long iteration = 0;

        while (log_f > log_f_min) {
            // A sweep consists of N single-spin trial updates.
            for (long long sweep = 0; sweep < sweepsPerCheck; ++sweep) {
                for (int step = 0; step < N; ++step) {
                    singleSpinUpdate();
                }
            }

            double minHist = 0.0;
            double meanHist = 0.0;
            const bool hasSamples = histogramStatistics(minHist, meanHist);
            const double ratio =
                (hasSamples && meanHist > 0.0) ? minHist / meanHist : 0.0;
            const bool isFlat = hasSamples && ratio >= flatness;

            flatFile << iteration << " "
                     << std::setprecision(10) << log_f << " "
                     << minHist << " "
                     << meanHist << " "
                     << ratio << " "
                     << (isFlat ? 1 : 0) << "\n";

            writeHistogram(histFile, iteration);
            writeLogDOS(dosFile);

            if (isFlat) {
                // f -> sqrt(f), or equivalently ln(f) -> ln(f) / 2.
                log_f /= 2.0;

                // Keep the final stage's histogram for the final output.
                if (log_f > log_f_min) {
                    std::fill(hist.begin(), hist.end(), 0.0);
                }
            }

            ++iteration;
        }

        writeHistogram(histFile, -1);
        writeLogDOS(dosFile);

        std::cout << "Finished. Final log modification factor: "
                  << log_f << "\n";
    }

private:
    int L;
    int N;
    double flatness;
    double log_f;
    double log_f_min;

    std::vector<int> spins;
    int energy = 0;
    int Emin = 0;
    int Emax = 0;
    int nBins = 0;
    std::vector<double> hist;
    std::vector<double> logDOS;

    std::mt19937 rng;
    std::uniform_real_distribution<double> uniform01;
    std::uniform_int_distribution<int> site;

    static int checkedSiteCount(int latticeSize) {
        if (latticeSize < 2) {
            throw std::invalid_argument("Lattice size must be at least 2.");
        }

        const long long count =
            static_cast<long long>(latticeSize) * latticeSize;
        if (count > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Lattice is too large.");
        }
        return static_cast<int>(count);
    }

    int index(int i, int j) const {
        return i * L + j;
    }

    int initialEnergy() const {
        int E = 0;
        for (int i = 0; i < L; ++i) {
            for (int j = 0; j < L; ++j) {
                const int right = (j + 1) % L;
                const int down = (i + 1) % L;
                E -= spins[index(i, j)] * spins[index(i, right)];
                E -= spins[index(i, j)] * spins[index(down, j)];
            }
        }
        return E;
    }

    void buildEnergyBins() {
        // Energies lie between -2N and 2N and change in steps of 4.
        Emin = -2 * N;
        Emax = 2 * N;
        nBins = N + 1;
    }

    int energyBin(int E) const {
        const int offset = E - Emin;
        if (offset < 0 || offset % 4 != 0) {
            throw std::runtime_error("Energy is outside the expected bin grid.");
        }

        const int bin = offset / 4;
        if (bin >= nBins) {
            throw std::runtime_error("Energy is outside the expected range.");
        }
        return bin;
    }

    void singleSpinUpdate() {
        // Both coordinates must be sampled from [0, L-1].
        const int i = site(rng);
        const int j = site(rng);
        const int center = index(i, j);

        const int up = index((i - 1 + L) % L, j);
        const int down = index((i + 1) % L, j);
        const int left = index(i, (j - 1 + L) % L);
        const int right = index(i, (j + 1) % L);

        const int neighborSum =
            spins[up] + spins[down] + spins[left] + spins[right];

        const int deltaE = 2 * spins[center] * neighborSum;
        const int newEnergy = energy + deltaE;

        const int oldBin = energyBin(energy);
        const int newBin = energyBin(newEnergy);

        const double logAcceptance = logDOS[oldBin] - logDOS[newBin];
        const bool accepted =
            logAcceptance >= 0.0 ||
            std::log(uniform01(rng)) < logAcceptance;

        if (accepted) {
            spins[center] *= -1;
            energy = newEnergy;
            logDOS[newBin] += log_f;
            hist[newBin] += 1.0;
        } else {
            logDOS[oldBin] += log_f;
            hist[oldBin] += 1.0;
        }
    }

    /* Calculate flatness over bins sampled during this stage. Some Energy
       values on a finite lattice may be physically unreachable. */
    bool histogramStatistics(double& minHist, double& meanHist) const {
        double sum = 0.0;
        minHist = std::numeric_limits<double>::infinity();
        std::size_t sampledBins = 0;

        for (double count : hist) {
            if (count > 0.0) {
                sum += count;
                minHist = std::min(minHist, count);
                ++sampledBins;
            }
        }

        if (sampledBins == 0) {
            minHist = 0.0;
            meanHist = 0.0;
            return false;
        }

        meanHist = sum / static_cast<double>(sampledBins);
        return true;
    }

    void writeHistogram(std::ofstream& out, long long iteration) const {
        out << "# iteration " << iteration
            << " log_f " << log_f << "\n";

        for (int b = 0; b < nBins; ++b) {
            const int E = Emin + 4 * b;
            out << b << " " << E << " "
                << std::setprecision(12) << hist[b] << "\n";
        }
        out << "\n";
    }

    void writeLogDOS(std::ofstream& out) const {
        for (int b = 0; b < nBins; ++b) {
            const int E = Emin + 4 * b;
            out << b << " " << E << " "
                << std::setprecision(12) << logDOS[b] << "\n";
        }
        out << "\n";
    }
};

int main(int argc, char** argv) {
    try {
        const int L = (argc > 1) ? std::stoi(argv[1]) : 8;
        const double flatness = (argc > 2) ? std::stod(argv[2]) : 0.90;
        const double log_f0 = (argc > 3) ? std::stod(argv[3]) : 1.0;
        const double target_log_f =
            (argc > 4) ? std::stod(argv[4]) : 1.0e-8;
        const long long sweepsPerCheck =
            (argc > 5) ? std::stoll(argv[5]) : 1000;

        WangLandau2DIsing wl(L, flatness, log_f0, target_log_f);
        wl.run(sweepsPerCheck);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
}
}

/*
Compile and run:

   bash

g++ -O3 -std=c++17 wang_landau.cpp -o wang_landau

./wang_landau 8 0.90 1.0 1e-8 1000


This produces:

- `flatness.dat`: iteration, current $\ln f$, minimum histogram, mean histogram, flatness ratio, and whether the flatness test passed;
- `histogram.dat`: histogram after each flatness check;
- `log_dos.dat`: current estimate of $\ln g(E)$.

The program uses the standard Wang–Landau acceptance rule: propose a Spin flip, compare the current and proposed Energy bins in the density of states, accept with probability $\min[1,g(E_{\rm old})/g(E_{\rm new})]$, then increment the histogram and update $\ln g$ for the visited state.

   Flatness criterion

For a histogram $H(E)$ over $N_E$ accessible Energy bins, the conventional flatness criterion is

$
\min_E H(E) \ge p\,\langle H\rangle,
\qquad
\langle H\rangle=\frac{1}{N_E}\sum_E H(E),
$

where $p$ is commonly $0.8$ or $0.9$.

In the C++ code, this is implemented as:

   cpp

double meanHist = mean(hist);
double minHist = minimum(hist);
double ratio = minHist / meanHist;
bool isFlat = (ratio >= flatness);
```

When `isFlat` is true, the code performs

   cpp

log_f /= 2.0;
std::fill(hist.begin(), hist.end(), 0.0);
```

which is equivalent to $f\leftarrow\sqrt f$, because $f = \exp(\ln f)$.

   Gnuplot scripts

Save as `plot_flatness.gp`.

   gnuplot

 plot_flatness.gp

set terminal pngcairo size 900,600 enhanced
set output "flatness.png"

set title "Wang-Landau histogram flatness"
set xlabel "Monte Carlo iteration"
set ylabel "Histogram flatness ratio"
set yrange [0:1.05]
set grid
set key top left
EOF

plot "flatness.dat" using 1:5 with lines lw 2 title "min H(E) / <H>", \
     0.90 lc rgb "red" lw 2 title "flatness threshold p = 0.90"
EOF

Run:

   bash

gnuplot plot_flatness.gp
```

This plots the ratio $\min_EH(E)/\langle H\rangle$ against iteration. A value reaching the horizontal threshold line indicates that the current Wang–Landau stage is considered flat.
v  mk m,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,
Save as `plot_histogram.gp`.

   gnuplot

 plot_histogram.gp

set terminal pngcairo size 900,600 enhanced
set output "histogram_final.png"

set title "Final Wang-Landau energy histogram"
set xlabel "Energy E"
set ylabel "Histogram count H(E)"
set grid
set key top right

plot "histogram.dat" using 2:3 every ::1 with lines lw 2 title "H(E)"

Save as `plot_logdos.gp`.

   gnuplot

  plot_logdos.gp

set terminal pngcairo size 900,600 enhanced
set output "log_dos_final.png"

set title "Wang-Landau estimate of log density of states"
set xlabel "Energy E"
set ylabel "ln g(E)"
set grid
set key top left

plot "log_dos.dat" using 2:3 every ::1 with lines lw 2 title "ln g(E)"
```

Run all three:

   bash

gnuplot plot_flatness.gp
gnuplot plot_histogram.gp
gnuplot plot_logdos.gp
```


   Notes on the Energy bins

For an $L\times L$ periodic Ising model, the program uses

$
E = -\sum_{\langle ij\rangle}s_is_j,
$

so $E$ ranges from $-2N$ to $2N$ in steps of 4. The mapping

$
b(E) = \frac{E-E_{\min}}{4}
$

therefore gives $N+1$ bins. The histogram should eventually become approximately constant across all accessible Energies; the flatness ratio is the practical numerical measure of that property.

For production calculations, use a larger system, more sweeps per flatness check, and a lower final $\ln f$, e.g. $10^{-10}$ or smaller; the simple fixed-sweep check is intended as a clear teaching implementation.
*/
