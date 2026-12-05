# Laporan Project UAS Pemrosesan Paralel

## Paralelisasi Simulasi N-Body Gravitasi dengan OpenMP dan CUDA

Mata kuliah: Pemrosesan Paralel, Program Studi Sistem Komputer, Politeknik Negeri Sriwijaya

Kelompok: [nomor kelompok]

Anggota: [Nama 1 (NIM)], [Nama 2 (NIM)], [Nama 3 (NIM)], [Nama 4 (NIM)]

Repositori: https://github.com/BintangDwiCahyaDati/nbody-uas

## Abstrak

Project ini mempercepat simulasi N-body gravitasi, yaitu perhitungan gerak banyak benda yang saling tarik-menarik dengan kompleksitas O(N²) per langkah waktu. Kami membuat tiga versi program dengan input dan keluaran yang sama (serial, OpenMP, dan CUDA) dan membandingkannya dalam satu run penuh di Google Colab dengan GPU T4. Profiling menunjukkan fungsi perhitungan gaya memakan 91,35% waktu serial. Pada N = 20.000 benda dan 20 langkah, versi serial membutuhkan 58,73 detik. OpenMP dengan 2 thread membutuhkan 53,08 detik (speedup 1,11×), CUDA fp64 membutuhkan 2,10 detik (speedup 27,9×), dan CUDA fp32 dengan blok 64 membutuhkan 0,184 detik (speedup 319,8×). Semua versi paralel menghasilkan hasil yang sesuai dengan acuan serial, dan GPU mulai lebih cepat daripada CPU pada sekitar N = 500.

## 1. Pendahuluan

### 1.1 Latar belakang

Simulasi N-body dipakai untuk mempelajari gerak benda yang saling memengaruhi lewat gaya gravitasi, misalnya bintang dalam galaksi atau partikel dalam simulasi fisika. Setiap benda dipengaruhi oleh semua benda lain, sehingga satu langkah waktu membutuhkan N × N perhitungan gaya. Kalau N dilipatduakan, kerjanya naik sekitar empat kali lipat. Pada pengukuran kami, waktu serial naik dari 15,31 detik (N = 10.000) menjadi 58,73 detik (N = 20.000), yaitu sekitar 3,8 kali, mendekati perkiraan teori sebesar 4 kali.

Simulasi yang sebenarnya butuh ribuan sampai jutaan langkah, jadi waktu serial cepat menjadi masalah. Karena tiap benda dapat dihitung hampir tanpa bergantung pada benda lain, masalah ini cocok untuk diparalelkan.

### 1.2 Rumusan masalah

1. Bagian mana dari simulasi N-body serial yang menjadi hotspot dan dapat diparalelkan?
2. Seberapa besar speedup yang dihasilkan OpenMP dan CUDA dibandingkan versi serial?
3. Apakah hasil versi paralel tetap benar dibandingkan versi serial?
4. Bagaimana skalabilitas versi paralel terhadap ukuran masalah dan jumlah thread?

### 1.3 Tujuan

Membuat versi serial, OpenMP, dan CUDA dari simulasi N-body; menemukan hotspot lewat profiling; memastikan kebenaran hasil paralel; dan mengukur waktu, speedup, efisiensi, serta skalabilitasnya di Google Colab.

### 1.4 Batasan

Simulasi menggunakan perhitungan langsung semua pasangan benda (bukan algoritma pendekatan seperti Barnes-Hut), integrator leapfrog, dan seluruh pengujian dijalankan dalam satu sesi Google Colab.

## 2. Dasar Teori

**Simulasi N-body dan leapfrog.** Percepatan benda i dihitung dari semua benda j: a_i = Σ G m_j (r_j − r_i) / (|r_j − r_i|² + ε²)^(3/2), dengan ε sebagai softening supaya tidak terjadi pembagian dengan nol saat dua benda sangat dekat. Integrator leapfrog (kick-drift-kick) dipilih karena sederhana dan menjaga energi dengan baik untuk waktu yang lama.

**Speedup dan efisiensi.** Speedup S = T_serial / T_paralel, dan efisiensi E = S / P dengan P jumlah thread. Efisiensi 1 berarti penambahan thread memberi percepatan ideal.

**Hukum Amdahl.** Jika p adalah fraksi program yang bisa diparalelkan, speedup maksimum dengan P unit adalah 1 / ((1 − p) + p / P). Semakin besar bagian serial, semakin kecil speedup yang bisa dicapai.

**OpenMP** membagi iterasi loop ke beberapa thread CPU yang berbagi memori. **CUDA** menjalankan ribuan thread di GPU, dengan shared memory per blok yang dapat dipakai untuk mengurangi akses memori global.

## 3. Metodologi

### 3.1 Lingkungan percobaan

| Komponen | Keterangan |
| --- | --- |
| Platform | Google Colab, satu sesi runtime dengan GPU T4 |
| CPU | 2 core Intel Xeon 2,00 GHz |
| Memori | 12 GB |
| Kompiler | g++ 13.3.0 (-O2, OpenMP dengan -fopenmp); nvcc (-arch=native) untuk CUDA |
| GPU | NVIDIA Tesla T4 |

Catatan: seluruh hasil di bagian 4 (CPU dan GPU) berasal dari satu run penuh di runtime T4, sehingga semua versi diukur pada kondisi mesin yang sama. Angka pada proposal berasal dari run awal tanpa GPU di mesin dengan CPU Xeon 2,20 GHz, jadi sedikit berbeda.

### 3.2 Implementasi

Tiga program memakai inisialisasi acak dengan seed yang sama (mt19937_64, seed 42), parameter G = 1, softening 0,01, dan dt = 0,001, serta format keluaran yang sama, sehingga hasilnya dapat dibandingkan.

- **Serial** (nbody_serial.cpp): baseline dengan fungsi computeForces, kick, drift, dan totalEnergy.
- **OpenMP** (nbody_omp.cpp): loop luar computeForces (per benda i) dibagi ke thread dengan schedule runtime; kick dan drift paralel; energi dengan reduction. Urutan penjumlahan pada loop j sama dengan serial.
- **CUDA** (nbody_cuda.cu): satu thread GPU menangani satu benda i, benda j dimuat per tile ke shared memory, dan data tetap di GPU antar langkah (transfer hanya di awal dan akhir). Energi dihitung dalam double. Tersedia varian presisi tunggal (fp32) dan pilihan ukuran blok.

### 3.3 Dekomposisi

Dekomposisi yang dipakai adalah dekomposisi data: N benda dibagi ke thread, satu benda i per unit kerja, sedangkan benda j dibaca bersama. Tiap benda i hanya menulis percepatannya sendiri, sehingga tidak ada race condition. Loop langkah waktu tetap berurutan karena langkah berikutnya membutuhkan hasil langkah sebelumnya.

### 3.4 Skenario pengujian

| Parameter | Nilai |
| --- | --- |
| Ukuran masalah (N) | 100, 200, 500, 1.000, 2.000, 5.000, 10.000, 20.000 |
| Langkah waktu | 20 |
| Jumlah thread OpenMP | 1 dan 2 |
| Penjadwalan OpenMP | static, dynamic, guided |
| Ukuran blok CUDA | 64, 128, 256, 512 |
| Presisi CUDA | fp64 dan fp32 |
| Pengulangan | 5 kali per konfigurasi (rata-rata dan simpangan baku) |

Waktu yang diukur (t_total) mencakup perhitungan gaya, pembaruan posisi dan kecepatan, serta energi. Inisialisasi data host tidak dihitung. Untuk CUDA, transfer host-GPU dihitung, sedangkan inisialisasi konteks, alokasi memori, dan pemanasan kernel tidak.

## 4. Hasil dan Pembahasan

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

## 5. Kesimpulan dan Saran

### 5.1 Kesimpulan

1. Hotspot program adalah perhitungan gaya antar benda (91,35% waktu serial), dengan kompleksitas O(N²) yang terkonfirmasi dari kemiringan log-log 2,01. Throughput serial sekitar 0,15 miliar interaksi per detik.
2. Semua versi paralel menghasilkan hasil yang sesuai dengan serial: OpenMP identik, CUDA fp64 berbeda sekitar 1e-16, dan CUDA fp32 sekitar 5e-07 (toleransi 1e-4).
3. OpenMP dengan 2 thread di Colab hanya memberi speedup 1,11× pada N = 20.000 (efisiensi sekitar 55%), dan pilihan schedule tidak berpengaruh nyata.
4. CUDA memberi speedup 27,9× (fp64) dan 319,8× (fp32, blok 64) pada N = 20.000. GPU mulai lebih cepat daripada CPU pada sekitar N = 500.
5. Untuk ukuran masalah besar, GPU jauh lebih efektif daripada CPU 2 vCPU Colab, dan ketiga target speedup pada proposal tercapai.

### 5.2 Saran

- Menguji OpenMP di mesin dengan core fisik lebih banyak, dan mencatat informasi core CPU untuk membuktikan dugaan hyper-threading.
- Menjalankan pengujian di lebih dari satu sesi Colab untuk menilai kestabilan waktu.
- Mengurangi waktu perhitungan energi pada versi fp32 (misalnya menghitungnya lebih jarang atau dalam fp32) karena menjadi bagian terbesar dari sisa waktu.
- Mencoba algoritma yang lebih efisien seperti Barnes-Hut untuk N yang jauh lebih besar, dan MPI bila tersedia beberapa node.

## Daftar Pustaka

- Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. AFIPS Spring Joint Computer Conference.
- Nyland, L., Harris, M., dan Prins, J. (2007). Fast N-Body Simulation with CUDA. GPU Gems 3, Bab 31. NVIDIA.
- OpenMP Architecture Review Board. OpenMP Application Programming Interface.
- NVIDIA. CUDA C Programming Guide.

## Lampiran

### A. Berkas proyek

Kode sumber (src), notebook Colab, hasil pengujian, dan laporan ini tersedia di repositori GitHub kelompok (tautan di bagian awal laporan).
