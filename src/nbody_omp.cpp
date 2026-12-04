// N-body gravitasi - VERSI OpenMP
// Pemakaian: ./nbody_omp N STEPS [SEED] [dump.bin | -] [THREADS]
// Penjadwalan loop gaya diatur lewat variabel lingkungan OMP_SCHEDULE (static/dynamic/guided).
#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;

static const double G = 1.0, EPS = 1e-2, DT = 1e-3;

struct Bodies {
    int n;
    vector<double> x, y, z, vx, vy, vz, ax, ay, az, m;
    Bodies(int n) : n(n), x(n), y(n), z(n), vx(n), vy(n), vz(n),
                    ax(n), ay(n), az(n), m(n) {}
};

void init(Bodies& b, unsigned seed) {  // tetap serial (identik dengan versi serial)
    mt19937_64 rng(seed);
    uniform_real_distribution<double> pos(-1.0, 1.0), vel(-0.1, 0.1);
    for (int i = 0; i < b.n; i++) {
        b.x[i] = pos(rng); b.y[i] = pos(rng); b.z[i] = pos(rng);
        b.vx[i] = vel(rng); b.vy[i] = vel(rng); b.vz[i] = vel(rng);
        b.m[i] = 1.0 / b.n;
    }
}

// HOTSPOT yang diparalelkan: loop luar (per benda i) dibagi ke thread.
// Tiap i hanya menulis ax[i],ay[i],az[i] -> tidak ada race condition.
// Urutan penjumlahan di loop j sama dengan versi serial -> hasil identik.
void computeForces(Bodies& b) {
    const int n = b.n;
    #pragma omp parallel for schedule(runtime)
    for (int i = 0; i < n; i++) {
        double axi = 0, ayi = 0, azi = 0;
        for (int j = 0; j < n; j++) {
            double dx = b.x[j] - b.x[i];
            double dy = b.y[j] - b.y[i];
            double dz = b.z[j] - b.z[i];
            double r2 = dx * dx + dy * dy + dz * dz + EPS * EPS;
            double inv = 1.0 / sqrt(r2);
            double s = G * b.m[j] * inv * inv * inv;
            axi += s * dx; ayi += s * dy; azi += s * dz;
        }
        b.ax[i] = axi; b.ay[i] = ayi; b.az[i] = azi;
    }
}

void kick(Bodies& b, double h) {
    const int n = b.n;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        b.vx[i] += h * b.ax[i]; b.vy[i] += h * b.ay[i]; b.vz[i] += h * b.az[i];
    }
}
void drift(Bodies& b, double h) {
    const int n = b.n;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        b.x[i] += h * b.vx[i]; b.y[i] += h * b.vy[i]; b.z[i] += h * b.vz[i];
    }
}

// Loop j dimulai dari i+1 (segitiga) -> beban tidak seragam -> dynamic + reduction
double totalEnergy(const Bodies& b) {
    const int n = b.n;
    double ek = 0, ep = 0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+ : ek, ep)
    for (int i = 0; i < n; i++) {
        ek += 0.5 * b.m[i] * (b.vx[i]*b.vx[i] + b.vy[i]*b.vy[i] + b.vz[i]*b.vz[i]);
        for (int j = i + 1; j < n; j++) {
            double dx = b.x[j]-b.x[i], dy = b.y[j]-b.y[i], dz = b.z[j]-b.z[i];
            ep -= G * b.m[i] * b.m[j] / sqrt(dx*dx + dy*dy + dz*dz + EPS*EPS);
        }
    }
    return ek + ep;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "Pemakaian: %s N STEPS [SEED] [dump.bin|-] [THREADS]\n", argv[0]); return 1; }
    int n = atoi(argv[1]), steps = atoi(argv[2]);
    unsigned seed = argc > 3 ? atoi(argv[3]) : 42;
    const char* dump = (argc > 4 && strcmp(argv[4], "-") != 0) ? argv[4] : nullptr;
    int threads = argc > 5 ? atoi(argv[5]) : omp_get_max_threads();
    omp_set_num_threads(threads);

    Bodies b(n);
    init(b, seed);

    double tForce = 0, tUpdate = 0, tEnergy = 0;
    auto sec = [](Clock::time_point a, Clock::time_point c) { return chrono::duration<double>(c - a).count(); };

    auto T0 = Clock::now();
    auto t = Clock::now();
    double e0 = totalEnergy(b);
    tEnergy += sec(t, Clock::now());

    t = Clock::now(); computeForces(b); tForce += sec(t, Clock::now());
    for (int s = 0; s < steps; s++) {
        t = Clock::now(); kick(b, 0.5 * DT); drift(b, DT); tUpdate += sec(t, Clock::now());
        t = Clock::now(); computeForces(b);                tForce  += sec(t, Clock::now());
        t = Clock::now(); kick(b, 0.5 * DT);               tUpdate += sec(t, Clock::now());
    }
    t = Clock::now();
    double e1 = totalEnergy(b);
    tEnergy += sec(t, Clock::now());
    double tTotal = sec(T0, Clock::now());

    double checksum = 0;
    for (int i = 0; i < n; i++) checksum += b.x[i] + b.y[i] + b.z[i];

    if (dump) {
        FILE* f = fopen(dump, "wb");
        fwrite(b.x.data(), sizeof(double), n, f);
        fwrite(b.y.data(), sizeof(double), n, f);
        fwrite(b.z.data(), sizeof(double), n, f);
        fclose(f);
    }
    printf("N=%d steps=%d threads=%d t_force=%.6f t_update=%.6f t_energy=%.6f t_total=%.6f "
           "E0=%.10e E1=%.10e drift=%.3e checksum=%.10f\n",
           n, steps, threads, tForce, tUpdate, tEnergy, tTotal, e0, e1, fabs((e1 - e0) / e0), checksum);
    return 0;
}
