NVCC ?= nvcc
ARCH ?= sm_75
NVCC_FLAGS ?= -O3 -arch=$(ARCH)

all: libxeno_dp4a_exact.so xeno_top7_3bit_v2 libxeno_qwen_top15.so xeno_holder_kv xeno_wave3d libxeno_xpv4_dp4a.so xeno_vocab_horizon xeno_vocab_horizon_2stage libxeno_deltanet_cuda.so bench_deltanet_cuda libxeno_mla_zipkv_cuda.so bench_mla_zipkv_cuda libxeno_maxspeed_cuda.so bench_maxspeed_cuda libxeno_dsv41_csa2_kv_cuda.so bench_dsv41_csa2_kv_cuda libxeno_dsv41_csa2_q2h8_cuda.so bench_dsv41_csa2_q2h8_cuda libxeno_e8_cuda.so bench_e8_cuda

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

libxeno_deltanet_cuda.so: xeno_deltanet_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC $< -o $@

bench_deltanet_cuda: xeno_deltanet_cuda.cu ../xeno_deltanet.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DXENO_DN_CUDA_MAIN -I.. $< -o $@

libxeno_mla_zipkv_cuda.so: xeno_mla_zipkv_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC $< -o $@

bench_mla_zipkv_cuda: xeno_mla_zipkv_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DXENO_MLA_CUDA_MAIN -I. $< -o $@

libxeno_maxspeed_cuda.so: xeno_maxspeed_cuda.cu ../xeno_spear_policy.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC -I.. $< -o $@

bench_maxspeed_cuda: xeno_maxspeed_cuda.cu ../xeno_spear_policy.h ../xeno_deltanet.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DXENO_MAXSPEED_CUDA_MAIN -I.. $< -o $@

libxeno_dsv41_csa2_kv_cuda.so: xeno_dsv41_csa2_kv_cuda.cu ../xeno_spear_policy.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC -I.. $< -o $@

bench_dsv41_csa2_kv_cuda: xeno_dsv41_csa2_kv_cuda.cu ../xeno_spear_policy.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DXENO_DSV41_CSA2_MAIN -I.. $< -o $@

libxeno_dsv41_csa2_q2h8_cuda.so: xeno_dsv41_csa2_q2h8_cuda.cu ../xeno_e8_codec.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC -I.. $< -o $@

bench_dsv41_csa2_q2h8_cuda: bench_dsv41_csa2_q2h8_cuda.cu xeno_dsv41_csa2_q2h8_cuda.cu ../xeno_e8_codec.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I.. bench_dsv41_csa2_q2h8_cuda.cu xeno_dsv41_csa2_q2h8_cuda.cu -o $@

libxeno_e8_cuda.so: xeno_e8_cuda.cu ../xeno_e8_codec.h ../xeno_spear_policy.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC -I.. $< -o $@

bench_e8_cuda: xeno_e8_cuda.cu ../xeno_e8_codec.h ../xeno_spear_policy.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DXENO_E8_CUDA_MAIN -I.. $< -o $@

ptxas-csa2-q2h8: xeno_dsv41_csa2_q2h8_cuda.cu ../xeno_e8_codec.h
	@set -e; \
	tmp_o="$$(mktemp "$${TMPDIR:-/tmp}/xeno_csa2_q2h8_XXXXXX.o")"; \
	trap 'rm -f "$$tmp_o"' EXIT HUP INT TERM; \
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I.. -Xptxas=-v -c xeno_dsv41_csa2_q2h8_cuda.cu -o "$$tmp_o"

clean:
	rm -f libxeno_dp4a_exact.so libxeno_xpv4_dp4a.so xeno_top7_3bit_v2 libxeno_qwen_top15.so xeno_holder_kv xeno_wave3d xeno_vocab_horizon xeno_vocab_horizon_2stage libxeno_deltanet_cuda.so bench_deltanet_cuda libxeno_mla_zipkv_cuda.so bench_mla_zipkv_cuda libxeno_maxspeed_cuda.so bench_maxspeed_cuda libxeno_dsv41_csa2_kv_cuda.so bench_dsv41_csa2_kv_cuda libxeno_dsv41_csa2_q2h8_cuda.so bench_dsv41_csa2_q2h8_cuda libxeno_e8_cuda.so bench_e8_cuda

.PHONY: all clean ptxas-csa2-q2h8
