NVCC      := /usr/local/cuda/bin/nvcc
ARCH      := -arch=sm_121
NVCCFLAGS := -O3 -std=c++17 $(ARCH) --ptxas-options=-v -Xcompiler -Wall

TARGET    := ldpc_gb10

all: $(TARGET)

ar4ja_circulant_table.h: gen_ar4ja_layers.py ../../matrices/makeH_AR4JA.m
	python3 gen_ar4ja_layers.py

$(TARGET): ldpc_gb10.cu ar4ja_circulant_table.h
	$(NVCC) $(NVCCFLAGS) -o $@ ldpc_gb10.cu

verify: $(TARGET)
	./$(TARGET) --verify

clean:
	rm -f $(TARGET)

.PHONY: all verify clean
