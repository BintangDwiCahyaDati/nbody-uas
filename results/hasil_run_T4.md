# Hasil pengujian (run penuh di Google Colab, GPU T4)

Tabel di bawah ditranskripsi dari output notebook `notebook/nbody_gabungan_final.ipynb` pada satu run penuh
(runtime T4: 2 core Intel Xeon 2,00 GHz, 12 GB RAM, NVIDIA Tesla T4; 20 langkah waktu, 5 pengulangan, seed 42).
Berkas CSV dan grafik asli dari run yang sama (misalnya `correctness.csv`, `strong_scaling.csv`, `weak_scaling.csv`,
`omp_schedule.csv`, `cuda_block_precision.csv`, `hasil_perbandingan.png`) dapat diunggah ke folder ini.
Penjelasan dan pembahasan lengkap ada di `laporan/Laporan_UAS_Pemrosesan_Paralel.md`.

Semua hasil di bagian ini berasal dari satu run penuh di runtime T4 (20 langkah waktu, 5 pengulangan, seed 42). Hasil utamanya: CUDA fp64 27,9× lebih cepat daripada serial pada N = 20.000, CUDA fp32 sampai 319,8×, sedangkan OpenMP dengan 2 thread hanya 1,11×.

### 4.1 Profiling dan hotspot

Profiling gprof pada program serial (N = 5.000, 5 langkah) menunjukkan fungsi computeForces sebagai hotspot dengan porsi 91,35% waktu.

| Fungsi | Porsi waktu | Waktu (s) | Panggilan | Waktu per panggilan (ms) |
| --- | --- | --- | --- | --- |
| computeForces | 91,35% | 0,95 | 6 | 158,33 |
| totalEnergy | 8,65% | 0,09 | 2 | 45,00 |
| Pembangkit bilangan acak | 0,00% | 0,00 | 30.000 | 0,00 |

totalEnergy hanya dipanggil dua kali (awal dan akhir), jadi porsinya mengecil seiring bertambahnya langkah. Kemiringan log-log waktu serial terhadap N (untuk N ≥ 1.000) adalah 2,01, sesuai kompleksitas O(N²). Throughput serial sekitar 0,15 miliar interaksi per detik.

### 4.2 Kebenaran hasil

Posisi akhir dibandingkan dengan acuan serial (checksum 17,13342415; drift energi 4,03e-11). Seluruh versi lulus.

| Versi | Selisih absolut maks | Toleransi | Drift energi | Status |
| --- | --- | --- | --- | --- |
| OpenMP 1 thread | 0 | 1e-9 | 4,030e-11 | Lulus |
| OpenMP 2 thread | 0 | 1e-9 | 4,033e-11 | Lulus |
| OpenMP 4 thread | 0 | 1e-9 | 4,035e-11 | Lulus |
| OpenMP 2 thread, dynamic | 0 | 1e-9 | 4,033e-11 | Lulus |
| OpenMP 2 thread, guided | 0 | 1e-9 | 4,033e-11 | Lulus |
| CUDA fp64 | 1,110e-16 | 1e-9 | 4,035e-11 | Lulus |
| CUDA fp32 | 5,475e-07 | 1e-4 | 2,177e-09 | Lulus |

Versi OpenMP identik dengan serial karena urutan penjumlahan dibuat sama. CUDA fp64 berbeda hanya sekitar 1e-16, setingkat pembulatan bilangan double. CUDA fp32 berbeda sekitar 5e-07 dan drift energinya lebih besar (2,2e-09), tetapi tetap di bawah toleransi.

### 4.3 Waktu eksekusi, speedup, dan efisiensi

Waktu rata-rata dari 5 pengulangan (detik), speedup S = T_serial / T_paralel, dan efisiensi OpenMP E = S / 2:

| N | Serial | OpenMP 1 thread | OpenMP 2 thread | CUDA fp64 | Speedup OpenMP 2 | Speedup CUDA fp64 | Efisiensi OpenMP 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 0,0021 | 0,0020 | 0,2857 | 0,0080 | 0,01 | 0,26 | 0,004 |
| 200 | 0,0085 | 0,0091 | 0,0485 | 0,0114 | 0,17 | 0,74 | 0,087 |
| 500 | 0,0363 | 0,0364 | 0,0349 | 0,0270 | 1,04 | 1,35 | 0,521 |
| 1.000 | 0,1458 | 0,1458 | 0,1373 | 0,0808 | 1,06 | 1,81 | 0,531 |
| 2.000 | 0,6000 | 0,7238 | 0,5210 | 0,1289 | 1,15 | 4,65 | 0,576 |
| 5.000 | 4,1037 | 3,7881 | 3,4371 | 0,2950 | 1,19 | 13,91 | 0,597 |
| 10.000 | 15,3102 | 15,5954 | 13,4895 | 0,5555 | 1,13 | 27,56 | 0,567 |
| 20.000 | 58,7345 | 58,5834 | 53,0758 | 2,1036 | 1,11 | 27,92 | 0,553 |

**OpenMP.** Untuk N ≥ 500, speedup dengan 2 thread hanya 1,04 sampai 1,19 (efisiensi 52% sampai 60%). Pada N = 100 dan 200 OpenMP 2 thread justru lebih lambat. Waktu 0,2857 detik pada N = 100 sangat jauh dari 0,0020 detik untuk 1 thread, kemungkinan karena satu pengulangan yang sangat lambat (inisialisasi thread atau gangguan mesin bersama) yang menaikkan rata-rata. Titik janggal lain, seperti OpenMP 1 thread pada N = 2.000 (0,83×), kemungkinan juga fluktuasi mesin Colab. Kami tidak menarik kesimpulan dari titik-titik tersebut.

**CUDA.** GPU mulai lebih cepat daripada serial dan OpenMP pada sekitar N = 500 (speedup 1,35×). Di bawah itu, overhead peluncuran kernel dan transfer lebih besar daripada kerja yang dilakukan. Speedup naik tajam sampai N = 5.000 (13,9×), lalu mendatar di sekitar 27,6 sampai 27,9× pada N = 10.000 dan 20.000, yang menandakan GPU sudah dipakai penuh. Pada N = 20.000, CUDA fp64 sekitar 25× lebih cepat daripada OpenMP 2 thread. Dari total 2,104 detik, kernel gaya memakan 1,962 detik (sekitar 93%), transfer host-GPU hanya 0,0006 detik, dan sisanya (sekitar 0,14 detik) berasal dari perhitungan energi dan pembaruan posisi.

Throughput gaya pada N = 20.000 (jumlah interaksi N² × 21 dibagi waktu kernel gaya):

| Versi | Throughput (miliar interaksi per detik) |
| --- | --- |
| Serial | 0,15 |
| CUDA fp64 (blok 256) | 4,28 |
| CUDA fp32 (blok 64) | 187,9 |

### 4.4 Strong scaling dan weak scaling OpenMP

Strong scaling (N = 10.000 tetap, T_serial = 15,310 detik):

| Thread | Waktu (s) | Speedup | Efisiensi |
| --- | --- | --- | --- |
| 1 | 15,595 | 0,982 | 0,982 |
| 2 | 13,489 | 1,135 | 0,567 |

Weak scaling (kerja per thread tetap, N sebanding akar jumlah thread):

| Thread | N | Waktu (s) | Efisiensi weak |
| --- | --- | --- | --- |
| 1 | 8.000 | 9,206 | 1,000 |
| 2 | 11.314 | 17,005 | 0,541 |

Kedua uji sejalan: efisiensi dengan 2 thread berada di kisaran 54% sampai 57%. Versi 1 thread berbeda sangat kecil dari serial (efisiensi 0,982), jadi overhead OpenMP itu sendiri kecil.

### 4.5 Pengaruh penjadwalan OpenMP

N = 10.000, 2 thread (pengukuran terpisah, jadi sedikit berbeda dari tabel 4.3):

| Schedule | Waktu (s) | Simpangan baku | Speedup vs serial |
| --- | --- | --- | --- |
| static | 13,1644 | 0,0424 | 1,163 |
| dynamic | 13,0799 | 0,0937 | 1,171 |
| guided | 13,1357 | 0,1115 | 1,166 |

Selisih antar schedule kurang dari 1% dan masih dalam rentang simpangan baku, jadi pilihan schedule tidak berpengaruh nyata. Hal ini wajar karena beban per iterasi seragam (tiap benda i menghitung N interaksi).

### 4.6 CUDA: ukuran blok dan presisi

N = 20.000, 20 langkah, 5 pengulangan:

| Presisi | Blok | Total (s) | Simpangan baku | Kernel gaya (s) | Transfer (s) | Speedup vs serial |
| --- | --- | --- | --- | --- | --- | --- |
| fp64 | 64 | 2,0966 | 0,0587 | 1,9756 | 0,0006 | 28,01 |
| fp64 | 128 | 2,0834 | 0,0015 | 1,9599 | 0,0006 | 28,19 |
| fp64 | 256 | 2,0928 | 0,0007 | 1,9582 | 0,0006 | 28,06 |
| fp64 | 512 | 2,1402 | 0,0003 | 1,9605 | 0,0006 | 27,44 |
| fp32 | 64 | 0,1837 | 0,0004 | 0,0447 | 0,0003 | 319,80 |
| fp32 | 128 | 0,1975 | 0,0011 | 0,0433 | 0,0004 | 297,45 |
| fp32 | 256 | 0,2112 | 0,0023 | 0,0411 | 0,0003 | 278,07 |
| fp32 | 512 | 0,2638 | 0,0006 | 0,0395 | 0,0003 | 222,64 |

Pada fp64, ukuran blok 64 sampai 256 hampir sama (2,08 sampai 2,10 detik), dan blok 512 sedikit lebih lambat. Pada fp32, total waktu paling kecil di blok 64 (0,1837 detik, 319,8×) dan makin besar seiring ukuran blok. Penyebabnya belum kami uji. Dugaan kami terkait pemakaian shared memory dan jumlah blok yang aktif bersamaan di tiap multiprocessor.

fp32 membuat kernel gaya sekitar 44× lebih cepat daripada fp64 (0,0447 detik berbanding 1,9756 detik pada blok 64), sesuai sifat GPU T4 yang jauh lebih lambat pada presisi ganda. Total waktunya "hanya" sekitar 11× lebih cepat (0,1837 detik berbanding 2,0834 detik), karena sekitar 0,14 detik waktu total tidak ikut mengecil. Waktu itu kemungkinan besar perhitungan energi yang tetap dalam double. Harga fp32 adalah galat posisi yang lebih besar (sekitar 5e-07), tetapi masih jauh di bawah toleransi.

### 4.7 Pembahasan

**Target proposal.** Seluruh target speedup pada proposal tercapai pada N = 20.000:

| Versi | Target | Hasil | Status |
| --- | --- | --- | --- |
| OpenMP 2 thread | S ≥ 1,1× | 1,11× | Tercapai |
| CUDA fp64 | S ≥ 10× | 27,9× | Tercapai |
| CUDA fp32 | S ≥ 30× | 319,8× (blok 64) | Tercapai |

**Mengapa speedup OpenMP kecil.** Fraksi paralel terukur dari program adalah p = 1,0000 (gaya, update, dan energi semuanya diparalelkan), sehingga batas teori hukum Amdahl untuk 2 core adalah 2,00× dan bukan pembatas utama. Speedup nyata hanya sekitar 1,1× sampai 1,2×. Dugaan kami, dua vCPU Colab berbagi satu core fisik (hyper-threading), sehingga unit hitungnya tidak benar-benar berlipat dua. Dugaan ini belum kami buktikan karena informasi Thread(s) per core belum kami catat pada run ini. Untuk N kecil, overhead pembuatan dan sinkronisasi thread juga ikut membatasi.

**Mengapa CUDA jauh lebih cepat.** Perhitungan gaya antar benda bersifat seragam dan sangat paralel. GPU menjalankan ribuan thread sekaligus, dan tiling dengan shared memory mengurangi akses memori global. Transfer data hanya terjadi di awal dan akhir (0,03% dari total), sehingga tidak menjadi hambatan. Meskipun T4 lemah pada presisi ganda, CUDA fp64 tetap 27,9× lebih cepat, dan fp32 mencapai 319,8×.

**Keterbatasan.** Pengujian hanya dilakukan pada Colab dengan 2 vCPU, satu GPU T4, dan satu sesi run, sehingga waktu dapat berfluktuasi karena mesin dipakai bersama (terlihat pada beberapa titik N kecil). Ukuran masalah terbesar adalah N = 20.000, dan simulasi memakai perhitungan langsung semua pasangan benda.
