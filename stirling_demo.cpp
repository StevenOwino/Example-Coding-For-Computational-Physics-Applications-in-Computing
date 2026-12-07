#include <cmath>
#include <cstdio>
#include <initializer_list>

int main() {
    const double pi = 3.14159265358979323846;
    std::printf("%6s %14s %14s %14s %10s\n", "N", "ln N!", "N ln N - N",
                "with 1/2 ln(2 pi N)", "rel.err");
    for (int n : {5, 10, 20, 50, 100, 1000}) {
        double exact = std::lgamma(n + 1.0);              // ln N!, no overflow
        double lead  = n * std::log((double)n) - n;
        double full  = lead + 0.5 * std::log(2.0 * pi * n);
        std::printf("%6d %14.4f %14.4f %14.4f %10.2e\n", n, exact, lead, full,
                    std::fabs(exact - lead) / exact);
    }
    return 0;
}
