CC = gcc
AS = gcc
CFLAGS = -O3 -march=native -mtune=native -flto -ffast-math -fomit-frame-pointer
CFLAGS += -Wall -Wextra -Wpedantic -std=c11
CFLAGS += -I.
LDFLAGS = -lm -lpthread $(shell pkg-config --libs vulkan 2>/dev/null || echo "-lvulkan")

SRCS = ollasm-quants.c ollasm-format.c ollasm-tensor.c ollasm-vocab.c ollasm-sampler.c ollasm-grammar.c ollasm-batch.c olm_cpu.c qicf-format.c qicf-exec.c qicf-converter.c qicf-vk.c qicf-cow.c ollasm-model.c ollasm-bench.c

# Auto-detect host architecture for assembly kernels
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
    ASM_SRCS = ../kernels/asm/x86/dot_q4_0_avx512.S \
               ../kernels/asm/x86/dot_q4_0.S \
               ../kernels/asm/x86/dot_q4_0_sse2.S \
               ../kernels/asm/x86/dot_q4_0_sse.S \
               ../kernels/asm/x86/dot_q4_0_ssse3.S \
               ../kernels/asm/x86/matmul_avx2_fma_16x6.S \
               ../kernels/asm/x86/matmul_avx2.S \
               ../kernels/asm/x86/matmul_avx512.S \
               ../kernels/asm/x86/matmul_avx.S \
               ../kernels/asm/x86/matmul_fma4.S \
               ../kernels/asm/x86/matmul_sse.S
else ifeq ($(UNAME_M),aarch64)
    ASM_SRCS = $(wildcard ../kernels/asm/arm/*.S)
else ifneq (,$(filter riscv%,$(UNAME_M)))
    ASM_SRCS = $(wildcard ../kernels/asm/riscv/*.S)
else
    ASM_SRCS =
endif

OBJS = $(SRCS:.c=.o) $(ASM_SRCS:.S=.o)
TARGET = libollasm-core.a

TEST_SRCS = test_quants.c test_tensor.c test_qicf.c test_qicf_vk.c test_cow.c
TEST_BINS = $(TEST_SRCS:.c=)

all: $(TARGET)

$(TARGET): $(OBJS)
	ar rcs $@ $^

# Architecture-specific assembly compilation rules
../kernels/asm/x86/matmul_sse.o: ../kernels/asm/x86/matmul_sse.S
	$(AS) -c $< -o $@ -msse2 -mf16c

../kernels/asm/x86/matmul_avx.o: ../kernels/asm/x86/matmul_avx.S
	$(AS) -c $< -o $@ -mavx -mf16c

../kernels/asm/x86/matmul_fma4.o: ../kernels/asm/x86/matmul_fma4.S
	$(AS) -c $< -o $@ -mavx -mfma4

../kernels/asm/x86/matmul_avx2.o: ../kernels/asm/x86/matmul_avx2.S
	$(AS) -c $< -o $@ -mavx2 -mf16c -mfma

../kernels/asm/x86/matmul_avx2_fma_16x6.o: ../kernels/asm/x86/matmul_avx2_fma_16x6.S
	$(AS) -c $< -o $@ -mavx2 -mf16c -mfma

../kernels/asm/x86/matmul_avx512.o: ../kernels/asm/x86/matmul_avx512.S
	$(AS) -c $< -o $@ -mavx512f -mavx512cd -mf16c

../kernels/asm/x86/dot_q4_0_sse.o: ../kernels/asm/x86/dot_q4_0_sse.S
	$(AS) -c $< -o $@ -msse4.1

../kernels/asm/x86/dot_q4_0.o: ../kernels/asm/x86/dot_q4_0.S
	$(AS) -c $< -o $@ -mavx2 -mf16c

../kernels/asm/x86/dot_q4_0_avx512.o: ../kernels/asm/x86/dot_q4_0_avx512.S
	$(AS) -c $< -o $@ -mavx512f -mavx512bw

../kernels/asm/x86/dot_q4_0_sse2.o: ../kernels/asm/x86/dot_q4_0_sse2.S
	$(AS) -c $< -o $@ -msse2 -mfpmath=sse

../kernels/asm/x86/dot_q4_0_ssse3.o: ../kernels/asm/x86/dot_q4_0_ssse3.S
	$(AS) -c $< -o $@ -mssse3

../kernels/asm/x86/dot_q4_0_avx.o: ../kernels/asm/x86/dot_q4_0_avx.S
	$(AS) -c $< -o $@ -mavx -mf16c

../kernels/asm/x86/dot_q4_0_avxvnni.o: ../kernels/asm/x86/dot_q4_0_avxvnni.S
	$(AS) -c $< -o $@ -mavxvnni -mavx2 -mf16c

../kernels/asm/x86/dot_q4_0_avx512_vnni.o: ../kernels/asm/x86/dot_q4_0_avx512_vnni.S
	$(AS) -c $< -o $@ -mavx512f -mavx512bw -mavx512vnni

../kernels/asm/x86/dot_q4_0_avx512_bf16.o: ../kernels/asm/x86/dot_q4_0_avx512_bf16.S
	$(AS) -c $< -o $@ -mavx512f -mavx512bf16 -mavx512bw

../kernels/asm/x86/dot_q4_0_amx.o: ../kernels/asm/x86/dot_q4_0_amx.S
	$(AS) -c $< -o $@ -mamx-tile -mamx-int8

../kernels/asm/x86/matmul_ssse3.o: ../kernels/asm/x86/matmul_ssse3.S
	$(AS) -c $< -o $@ -mssse3

../kernels/asm/x86/matmul_avxvnni.o: ../kernels/asm/x86/matmul_avxvnni.S
	$(AS) -c $< -o $@ -mavxvnni -mavx2 -mfma

../kernels/asm/x86/matmul_avx512_vnni.o: ../kernels/asm/x86/matmul_avx512_vnni.S
	$(AS) -c $< -o $@ -mavx512f -mavx512vnni -mavx512cd

../kernels/asm/x86/matmul_avx512_bf16.o: ../kernels/asm/x86/matmul_avx512_bf16.S
	$(AS) -c $< -o $@ -mavx512f -mavx512bf16

../kernels/asm/x86/matmul_avx512_fp16.o: ../kernels/asm/x86/matmul_avx512_fp16.S
	$(AS) -c $< -o $@ -mavx512f -mavx512fp16

../kernels/asm/x86/matmul_amx.o: ../kernels/asm/x86/matmul_amx.S
	$(AS) -c $< -o $@ -mamx-tile -mamx-bf16

../kernels/asm/x86/%.o: ../kernels/asm/x86/%.S
	$(AS) -c $< -o $@ -mavx2 -mf16c

../kernels/asm/arm/%.o: ../kernels/asm/arm/%.S
	$(AS) -c $< -o $@

../kernels/asm/riscv/%.o: ../kernels/asm/riscv/%.S
	$(AS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

test_quants: test_quants.c $(TARGET)
	$(CC) $(CFLAGS) -o $@ test_quants.c -L. -lollasm-core $(LDFLAGS)

test_tensor: test_tensor.c $(TARGET)
	$(CC) $(CFLAGS) -o $@ test_tensor.c -L. -lollasm-core $(LDFLAGS)

test_qicf: test_qicf.c $(TARGET)
	$(CC) $(CFLAGS) -o $@ test_qicf.c -L. -lollasm-core $(LDFLAGS)

test_cow: test_cow.c $(TARGET)
	$(CC) $(CFLAGS) -o $@ test_cow.c -L. -lollasm-core $(LDFLAGS)

test_qicf_vk: test_qicf_vk.c $(TARGET)
	$(CC) $(CFLAGS) -o $@ test_qicf_vk.c -L. -lollasm-core $(LDFLAGS)

check: test_quants test_tensor test_qicf test_cow test_qicf_vk
	./test_quants
	./test_tensor
	./test_qicf
	./test_cow
	./test_qicf_vk

clean:
	rm -f $(OBJS) $(TARGET) *.o $(TEST_BINS)

.PHONY: all clean check
