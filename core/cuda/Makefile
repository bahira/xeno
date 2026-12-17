NVCC ?= nvcc
ARCH ?= sm_75
NVCC_FLAGS ?= -O3 -arch=$(ARCH)

all: libxeno_dp4a_exact.so xeno_top7_3bit_v2 libxeno_qwen_top15.so xeno_holder_kv xeno_wave3d libxeno_xpv4_dp4a.so xeno_vocab_horizon xeno_vocab_horizon_2stage

libxeno_dp4a_exact.so: xeno_dp4a_exact.cu
	$(NVCC) $(NVCC_FLAGS) --shared -Xcompiler -fPIC $< -o $@

libxeno_xpv4_dp4a.so: xeno_xpv4_dp4a.cu
	$(NVCC) $(NVCC_FLAGS) --use_fast_math --shared -Xcompiler -fPIC $< -o $@

xeno_top7_3bit_v2: xeno_top7_3bit_v2.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

libxeno_qwen_top15.so: xeno_qwen_top15.cu
	$(NVCC) $(NVCC_FLAGS) --shared -Xcompiler -fPIC $< -o $@

xeno_holder_kv: xeno_holder_kv.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

xeno_wave3d: xeno_wave3d.cu
	$(NVCC) $(NVCC_FLAGS) --fmad=false $< -o $@

xeno_vocab_horizon: xeno_vocab_horizon.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

xeno_vocab_horizon_2stage: xeno_vocab_horizon_2stage.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

clean:
	rm -f libxeno_dp4a_exact.so libxeno_xpv4_dp4a.so xeno_top7_3bit_v2 libxeno_qwen_top15.so xeno_holder_kv xeno_wave3d xeno_vocab_horizon xeno_vocab_horizon_2stage

.PHONY: all clean
