NVCC ?= nvcc
ARCH ?=
ARCHS ?= sm_75 sm_80 sm_86 sm_89 sm_90 sm_121
ifeq ($(strip $(ARCH)),)
  GENCODE := $(foreach a,$(ARCHS),-gencode arch=compute_$(patsubst sm_%,%,$(a)),code=$(a))
else
  GENCODE := -arch=$(ARCH)
endif
NVCC_FLAGS ?= -O3 $(GENCODE)

ALL_TARGETS := \
	libxeno_dp4a_exact.so \
	xeno_top7_3bit_v2 \
	libxeno_qwen_top15.so \
	xeno_holder_kv \
	xeno_wave3d \
	libxeno_xpv4_dp4a.so \
	xeno_vocab_horizon \
	xeno_vocab_horizon_2stage \
	libxeno_deltanet_cuda.so \
	bench_deltanet_cuda \
	libxeno_mla_zipkv_cuda.so \
	bench_mla_zipkv_cuda \
	libxeno_maxspeed_cuda.so \
	bench_maxspeed_cuda \
	libxeno_dsv41_csa2_kv_cuda.so \
	bench_dsv41_csa2_kv_cuda \
	libxeno_dsv41_csa2_q2h8_cuda.so \
	bench_dsv41_csa2_q2h8_cuda \
	libxeno_e8_cuda.so \
	bench_e8_cuda \
	libxeno_zipkv_cuda.so \
	libxeno_fitq2_cuda.so \
	bench_fitq2_cuda \
	libxeno_xnf8_cuda.so \
	xvm_v6_dgx_spark

all: bench_dsv41_csa2_q2h8_cuda $(filter-out bench_dsv41_csa2_q2h8_cuda,$(ALL_TARGETS))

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

libxeno_zipkv_cuda.so: xeno_zipkv_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC $< -o $@

libxeno_fitq2_cuda.so: xeno_fitq2_cuda.cu xeno_fitq2_cuda.h xeno_fitq2_cuda_math.cuh
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC -I.. -I. $< -o $@

bench_fitq2_cuda: xeno_fitq2_cuda.cu xeno_fitq2_cuda.h xeno_fitq2_cuda_math.cuh ../xeno_fitq2.h
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DXENO_FITQ2_CUDA_MAIN -I.. -I. $< -lm -o $@

libxeno_xnf8_cuda.so: xeno_xnf8_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -std=c++17 --shared -Xcompiler -fPIC $< -o $@

xvm_v6_dgx_spark: ../../cuda/xvm_v6_dgx_spark.cu
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $< -o $@

ptxas-csa2-q2h8: xeno_dsv41_csa2_q2h8_cuda.cu ../xeno_e8_codec.h
	@set -e; \
	tmp_o="$$(mktemp "$${TMPDIR:-/tmp}/xeno_csa2_q2h8_XXXXXX.o")"; \
	trap 'rm -f "$$tmp_o"' EXIT HUP INT TERM; \
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I.. -Xptxas=-v -c xeno_dsv41_csa2_q2h8_cuda.cu -o "$$tmp_o"

ptxas-audit:
	@set -e; \
	tmp_dir="$$(mktemp -d "$${TMPDIR:-/tmp}/xeno_ptxas_XXXXXX")"; \
	trap 'rm -rf "$$tmp_dir"' EXIT HUP INT TERM; \
	for src in xeno_dp4a_exact.cu xeno_xpv4_dp4a.cu xeno_top7_3bit_v2.cu xeno_qwen_top15.cu \
	           xeno_holder_kv.cu xeno_wave3d.cu xeno_vocab_horizon.cu xeno_vocab_horizon_2stage.cu \
	           xeno_deltanet_cuda.cu xeno_mla_zipkv_cuda.cu xeno_maxspeed_cuda.cu \
	           xeno_dsv41_csa2_kv_cuda.cu xeno_dsv41_csa2_q2h8_cuda.cu xeno_e8_cuda.cu \
	           xeno_zipkv_cuda.cu xeno_fitq2_cuda.cu xeno_xnf8_cuda.cu ../../cuda/xvm_v6_dgx_spark.cu; do \
		out="$$tmp_dir/$$(basename "$$src" .cu).o"; \
		log="$$tmp_dir/$$(basename "$$src" .cu).log"; \
		echo "=== ptxas $$src ==="; \
		if ! $(NVCC) $(NVCC_FLAGS) -std=c++17 -I.. -I. -Xptxas=-v -c "$$src" -o "$$out" >"$$log" 2>&1; then \
			cat "$$log" >&2; exit 1; \
		fi; \
		cat "$$log"; \
		if grep -Eq '[1-9][0-9]* bytes spill (stores|loads)|[1-9][0-9]* bytes lmem' "$$log"; then \
			echo "ERROR: register spill or lmem detected in $$src" >&2; exit 1; \
		fi; \
	done

clean:
	rm -f bench_dsv41_csa2_q2h8_cuda $(filter-out bench_dsv41_csa2_q2h8_cuda,$(ALL_TARGETS))

.PHONY: all clean ptxas-csa2-q2h8 ptxas-audit
