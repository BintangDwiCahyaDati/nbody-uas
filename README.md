# Simulasi N-Body: Serial vs OpenMP vs CUDA

Project UAS Pemrosesan Paralel

Simulasi gravitasi N-body (integrator leapfrog, kompleksitas O(N^2) per langkah) dalam tiga versi
dengan input, seed, dan format keluaran yang sama:

| File | Keterangan |
| --- | --- |
| `src/nbody_serial.cpp` | Versi serial, dasar perbandingan |
| `src/nbody_omp.cpp` | Versi OpenMP (pembanding di CPU) |
| `src/nbody_cuda.cu` | Versi CUDA dengan tiling shared memory (jalur utama) |
| `notebook/nbody_gabungan_final.ipynb` | Notebook Colab: kompilasi, uji kebenaran, benchmark, scaling, grafik, profiling |

## Kompilasi manual

```
make            # serial dan OpenMP
make cuda       # butuh GPU NVIDIA dan nvcc
make check      # uji cepat: OpenMP harus identik dengan serial
```

Pemakaian program:

```
./bin/nbody_serial N STEPS [SEED] [dump.bin | -]
./bin/nbody_omp    N STEPS [SEED] [dump.bin | -] [THREADS]     # OMP_SCHEDULE=static|dynamic|guided
./bin/nbody_cuda   N STEPS [SEED] [dump.bin | -] [BLOCK]
```

## Alur kerja git

- Branch per tugas: `serial`, `openmp`, `cuda`, `pengujian`. Gabungkan ke `main` lewat pull request.
- Syarat merge: uji kebenaran (sel 5 di notebook atau `make check`) lulus.
- Commit notebook hanya setelah output lamanya dibersihkan atau diganti hasil run terbaru.
- Hasil run (CSV dan grafik) disimpan di `results/` dengan nama yang menyebut tanggal dan runtime.

## Status

- Serial dan OpenMP: sudah diuji di Colab (tanpa GPU); hasil OpenMP identik dengan serial.
- CUDA: sudah ditulis, tetapi belum diuji pada GPU. Isi bagian hasil di bawah setelah run di T4.

## Hasil

_(isi setelah benchmark penuh: tabel waktu, speedup, efisiensi, scaling, titik impas CPU vs GPU)_

## Anggota kelompok

- [Fikri Afrian Nugraha] [09011382429149]
- [Bintang Dwi Cahya Dati] [09011382429129]
- [Fito Saputra] [09011382429159]
- [M.Zahid Royyan] [09011382429125]
- [M.Reiki Saputra] [09011382429139]