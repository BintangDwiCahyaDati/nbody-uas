# Kompilasi tiga versi N-body. Jalankan dari folder utama repositori.
CXX   ?= g++
NVCC  ?= nvcc
BIN   := bin

all: serial omp

$(BIN):
	mkdir -p $(BIN)

serial: $(BIN)
	$(CXX) -O2 -o $(BIN)/nbody_serial src/nbody_serial.cpp

omp: $(BIN)
	$(CXX) -O2 -fopenmp -o $(BIN)/nbody_omp src/nbody_omp.cpp

# Butuh GPU NVIDIA dan nvcc (di Colab: pilih runtime T4 GPU).
cuda: $(BIN)
	$(NVCC) -O2 -arch=native -o $(BIN)/nbody_cuda src/nbody_cuda.cu
	$(NVCC) -O2 -arch=native -DUSE_FLOAT -o $(BIN)/nbody_cuda_f32 src/nbody_cuda.cu

# Uji cepat: bandingkan hasil OpenMP dengan serial (N=500, 10 langkah).
check: serial omp
	$(BIN)/nbody_serial 500 10 42 $(BIN)/ref.bin
	$(BIN)/nbody_omp 500 10 42 $(BIN)/tmp.bin 2
	cmp $(BIN)/ref.bin $(BIN)/tmp.bin && echo "OK: hasil OpenMP identik dengan serial"

clean:
	rm -rf $(BIN)

.PHONY: all serial omp cuda check clean
