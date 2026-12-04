// N-body gravitasi - VERSI CUDA (tiling dengan shared memory)
// Pemakaian: ./nbody_cuda N STEPS [SEED] [dump.bin | -] [BLOCK]
// Presisi tunggal: kompilasi dengan -DUSE_FLOAT
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;

#ifdef USE_FLOAT
typedef float real;
static const int PREC = 32;
#else
typedef double real;
static const int PREC = 64;
#endif

#define GRAV 1.0
#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error di %s (baris %d): %s\n", #call, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static const double EPS = 1e-2, DT = 1e-3;

// Satu thread = satu benda i. Benda j dimuat per tile ke shared memory dan dipakai bersama satu blok.
__global__ void forcesKernel(const real* __restrict__ x, const real* __restrict__ y,
                             const real* __restrict__ z, const real* __restrict__ m,
                             real* ax, real* ay, real* az, int n, real eps2) {
    extern __shared__ real sh[];
    real* sx = sh;
    real* sy = sh + blockDim.x;
    real* sz = sh + 2 * blockDim.x;
    real* sm = sh + 3 * blockDim.x;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    real xi = 0, yi = 0, zi = 0;
    if (i < n) { xi = x[i]; yi = y[i]; zi = z[i]; }
    real axi = 0, ayi = 0, azi = 0;

    for (int tile = 0; tile < n; tile += blockDim.x) {
        int j = tile + threadIdx.x;
        if (j < n) { sx[threadIdx.x] = x[j]; sy[threadIdx.x] = y[j]; sz[threadIdx.x] = z[j]; sm[threadIdx.x] = m[j]; }
        else       { sx[threadIdx.x] = 0;    sy[threadIdx.x] = 0;    sz[threadIdx.x] = 0;    sm[threadIdx.x] = 0; }
        __syncthreads();
        int lim = min((int)blockDim.x, n - tile);
        for (int k = 0; k < lim; k++) {
            real dx = sx[k] - xi, dy = sy[k] - yi, dz = sz[k] - zi;
            real r2 = dx * dx + dy * dy + dz * dz + eps2;
#ifdef USE_FLOAT
            real inv = rsqrtf(r2);
#else
            real inv = (real)1.0 / sqrt(r2);
#endif
            real s = (real)GRAV * sm[k] * inv * inv * inv;
            axi += s * dx; ayi += s * dy; azi += s * dz;
        }
        __syncthreads();
    }
    if (i < n) { ax[i] = axi; ay[i] = ayi; az[i] = azi; }
}

__global__ void kickKernel(real* vx, real* vy, real* vz, const real* ax, const real* ay, const real* az, int n, real h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { vx[i] += h * ax[i]; vy[i] += h * ay[i]; vz[i] += h * az[i]; }
}
__global__ void driftKernel(real* x, real* y, real* z, const real* vx, const real* vy, const real* vz, int n, real h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { x[i] += h * vx[i]; y[i] += h * vy[i]; z[i] += h * vz[i]; }
}

// Energi selalu dihitung dalam double; hasil per benda dijumlahkan di host.
__global__ void energyKernel(const real* x, const real* y, const real* z,
                             const real* vx, const real* vy, const real* vz, const real* m,
                             double* e, int n, double eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double mi = m[i], xi = x[i], yi = y[i], zi = z[i];
    double ek = 0.5 * mi * ((double)vx[i]*vx[i] + (double)vy[i]*vy[i] + (double)vz[i]*vz[i]);
    double ep = 0;
    for (int j = i + 1; j < n; j++) {
        double dx = (double)x[j] - xi, dy = (double)y[j] - yi, dz = (double)z[j] - zi;
        ep -= GRAV * mi * (double)m[j] / sqrt(dx*dx + dy*dy + dz*dz + eps2);
    }
    e[i] = ek + ep;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "Pemakaian: %s N STEPS [SEED] [dump.bin|-] [BLOCK]\n", argv[0]); return 1; }
    int n = atoi(argv[1]), steps = atoi(argv[2]);
    unsigned seed = argc > 3 ? atoi(argv[3]) : 42;
    const char* dump = (argc > 4 && strcmp(argv[4], "-") != 0) ? argv[4] : nullptr;
    int block = argc > 5 ? atoi(argv[5]) : 256;
    int blocks = (n + block - 1) / block;
    size_t shmem = 4 * (size_t)block * sizeof(real);

    // Inisialisasi di host: identik dengan versi serial (urutan RNG sama)
    vector<double> X(n), Y(n), Z(n), VX(n), VY(n), VZ(n), M(n);
    mt19937_64 rng(seed);
    uniform_real_distribution<double> pos(-1.0, 1.0), vel(-0.1, 0.1);
    for (int i = 0; i < n; i++) {
        X[i] = pos(rng); Y[i] = pos(rng); Z[i] = pos(rng);
        VX[i] = vel(rng); VY[i] = vel(rng); VZ[i] = vel(rng);
        M[i] = 1.0 / n;
    }
    vector<real> hx(X.begin(), X.end()), hy(Y.begin(), Y.end()), hz(Z.begin(), Z.end());
    vector<real> hvx(VX.begin(), VX.end()), hvy(VY.begin(), VY.end()), hvz(VZ.begin(), VZ.end());
    vector<real> hm(M.begin(), M.end());
    vector<double> he(n);

    CUDA_CHECK(cudaFree(0));  // inisialisasi konteks CUDA (tidak dihitung dalam waktu)
    size_t bytes = (size_t)n * sizeof(real);
    real *dx, *dy, *dz, *dvx, *dvy, *dvz, *dax, *day, *daz, *dm;
    double* de;
    CUDA_CHECK(cudaMalloc(&dx, bytes));  CUDA_CHECK(cudaMalloc(&dy, bytes));  CUDA_CHECK(cudaMalloc(&dz, bytes));
    CUDA_CHECK(cudaMalloc(&dvx, bytes)); CUDA_CHECK(cudaMalloc(&dvy, bytes)); CUDA_CHECK(cudaMalloc(&dvz, bytes));
    CUDA_CHECK(cudaMalloc(&dax, bytes)); CUDA_CHECK(cudaMalloc(&day, bytes)); CUDA_CHECK(cudaMalloc(&daz, bytes));
    CUDA_CHECK(cudaMalloc(&dm, bytes));  CUDA_CHECK(cudaMalloc(&de, (size_t)n * sizeof(double)));

    auto sec = [](Clock::time_point a, Clock::time_point c) { return chrono::duration<double>(c - a).count(); };
    auto sync = [&]() { CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); };
    const real eps2 = (real)(EPS * EPS);
    const real hHalf = (real)(0.5 * DT), hFull = (real)DT;

    auto energy = [&]() -> double {
        energyKernel<<<blocks, block>>>(dx, dy, dz, dvx, dvy, dvz, dm, de, n, EPS * EPS);
        sync();
        CUDA_CHECK(cudaMemcpy(he.data(), de, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
        double s = 0;
        for (int i = 0; i < n; i++) s += he[i];
        return s;
    };

    // Pemanasan: luncurkan tiap kernel sekali (n=1) agar waktu muat modul tidak masuk t_total.
    // Isi buffer ditimpa oleh salinan H2D di bawah, jadi tidak memengaruhi hasil.
    forcesKernel<<<1, block, shmem>>>(dx, dy, dz, dm, dax, day, daz, 1, eps2);
    kickKernel<<<1, block>>>(dvx, dvy, dvz, dax, day, daz, 1, hHalf);
    driftKernel<<<1, block>>>(dx, dy, dz, dvx, dvy, dvz, 1, hFull);
    energyKernel<<<1, block>>>(dx, dy, dz, dvx, dvy, dvz, dm, de, 1, EPS * EPS);
    sync();

    double tForce = 0, tUpdate = 0, tEnergy = 0, tH2D = 0, tD2H = 0;
    auto T0 = Clock::now();
    auto t = Clock::now();
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dz, hz.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvx, hvx.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvy, hvy.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvz, hvz.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, hm.data(), bytes, cudaMemcpyHostToDevice));
    tH2D += sec(t, Clock::now());

    t = Clock::now(); double e0 = energy(); tEnergy += sec(t, Clock::now());

    t = Clock::now();
    forcesKernel<<<blocks, block, shmem>>>(dx, dy, dz, dm, dax, day, daz, n, eps2);
    sync(); tForce += sec(t, Clock::now());
    for (int s = 0; s < steps; s++) {
        t = Clock::now();
        kickKernel<<<blocks, block>>>(dvx, dvy, dvz, dax, day, daz, n, hHalf);
        driftKernel<<<blocks, block>>>(dx, dy, dz, dvx, dvy, dvz, n, hFull);
        sync(); tUpdate += sec(t, Clock::now());
        t = Clock::now();
        forcesKernel<<<blocks, block, shmem>>>(dx, dy, dz, dm, dax, day, daz, n, eps2);
        sync(); tForce += sec(t, Clock::now());
        t = Clock::now();
        kickKernel<<<blocks, block>>>(dvx, dvy, dvz, dax, day, daz, n, hHalf);
        sync(); tUpdate += sec(t, Clock::now());
    }
    t = Clock::now(); double e1 = energy(); tEnergy += sec(t, Clock::now());

    t = Clock::now();
    CUDA_CHECK(cudaMemcpy(hx.data(), dx, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hz.data(), dz, bytes, cudaMemcpyDeviceToHost));
    tD2H += sec(t, Clock::now());
    double tTotal = sec(T0, Clock::now());

    double checksum = 0;
    for (int i = 0; i < n; i++) checksum += (double)hx[i] + (double)hy[i] + (double)hz[i];
    if (dump) {  // selalu disimpan sebagai double agar mudah dibandingkan dengan acuan serial
        vector<double> out(3 * (size_t)n);
        for (int i = 0; i < n; i++) { out[i] = hx[i]; out[n + i] = hy[i]; out[2 * n + i] = hz[i]; }
        FILE* f = fopen(dump, "wb");
        fwrite(out.data(), sizeof(double), out.size(), f);
        fclose(f);
    }
    printf("N=%d steps=%d block=%d prec=%d t_force=%.6f t_update=%.6f t_energy=%.6f t_h2d=%.6f t_d2h=%.6f "
           "t_total=%.6f E0=%.10e E1=%.10e drift=%.3e checksum=%.10f\n",
           n, steps, block, PREC, tForce, tUpdate, tEnergy, tH2D, tD2H, tTotal, e0, e1,
           fabs((e1 - e0) / e0), checksum);
    cudaFree(dx); cudaFree(dy); cudaFree(dz); cudaFree(dvx); cudaFree(dvy); cudaFree(dvz);
    cudaFree(dax); cudaFree(day); cudaFree(daz); cudaFree(dm); cudaFree(de);
    return 0;
}
