cmake_minimum_required(VERSION 3.18)
project(xeno_spear_v3 VERSION 3.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Place all shared libraries (DLLs) and executables together so Windows CTest finds libxeno_spear_v3.dll automatically
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

option(XENO_BUILD_BENCHMARKS   "Build v3–v6 combos and benchmarks" ON)
if(APPLE)
    option(XENO_ENABLE_OPENMP  "Enable OpenMP parallel kernels"    OFF)
else()
    option(XENO_ENABLE_OPENMP  "Enable OpenMP parallel kernels"    ON)
endif()
option(XENO_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(XENO_FORCE_SCALAR       "Disable SIMD and build the portable scalar path" OFF)
set(XENO_ARM64 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(XENO_ARM64 ON)
endif()
set(XENO_X86_SIMD OFF)
if(NOT XENO_ARM64 AND NOT XENO_FORCE_SCALAR)
    set(XENO_X86_SIMD ON)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(XENO_HAS_OPENMP OFF)
if(XENO_ENABLE_OPENMP)
    find_package(OpenMP COMPONENTS C)
    if(OpenMP_C_FOUND)
        set(XENO_HAS_OPENMP ON)
    else()
        message(STATUS "[XENO] OpenMP not found for C compiler; building single-threaded fallback")
    endif()
endif()

add_library(xeno_compile_opts INTERFACE)
if(MSVC)
    if(XENO_X86_SIMD)
        target_compile_options(xeno_compile_opts INTERFACE /O2 /arch:AVX2 /W4)
    else()
        target_compile_options(xeno_compile_opts INTERFACE /O2 /W4)
    endif()
    if(XENO_WARNINGS_AS_ERRORS)
        target_compile_options(xeno_compile_opts INTERFACE /WX)
    endif()
else()
    if(XENO_X86_SIMD)
        target_compile_options(xeno_compile_opts INTERFACE -O3 -mavx2 -mfma -Wall -Wextra)
    else()
        target_compile_options(xeno_compile_opts INTERFACE -O3 -ffp-contract=off -Wall -Wextra)
    endif()
    if(NOT XENO_HAS_OPENMP)
        target_compile_options(xeno_compile_opts INTERFACE -Wno-unknown-pragmas)
    endif()
    if(NOT WIN32)
        target_compile_definitions(xeno_compile_opts INTERFACE _POSIX_C_SOURCE=200809L)
    endif()
    if(XENO_WARNINGS_AS_ERRORS)
        target_compile_options(xeno_compile_opts INTERFACE -Werror)
    endif()
    target_link_libraries(xeno_compile_opts INTERFACE m)
endif()
if(XENO_FORCE_SCALAR)
    target_compile_definitions(xeno_compile_opts INTERFACE XENO_FORCE_SCALAR=1)
endif()

# =============================================================================
# 1 & 2. XENO-CC Codegen + xeno_spear_v3 (x86_64 AVX2 path)
# =============================================================================
set(XENO_INSTALL_TARGETS xeno_exact xeno_xpv4_codex xeno_vocab_horizon)
set(SPEAR_LEDGER_JSON    "${CMAKE_CURRENT_SOURCE_DIR}/xenocc/ledger/spear_ledger.json")
set(SPEAR_CODEGEN_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/xenocc/codegen/xenocc_spear_codegen.py")
set(SPEAR_GEN_DIR        "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
set(SPEAR_GEN_HEADER     "${SPEAR_GEN_DIR}/generated_spear_epilogues.h")

if(XENO_X86_SIMD)
    file(MAKE_DIRECTORY "${SPEAR_GEN_DIR}")

    add_custom_command(
        OUTPUT "${SPEAR_GEN_HEADER}"
        COMMAND "${Python3_EXECUTABLE}" "${SPEAR_CODEGEN_SCRIPT}"
                --ledger "${SPEAR_LEDGER_JSON}"
                --out    "${SPEAR_GEN_HEADER}"
        DEPENDS "${SPEAR_LEDGER_JSON}" "${SPEAR_CODEGEN_SCRIPT}"
        COMMENT "[XENO-CC] Emitting AVX2 SPEAR epilogues from spear_ledger.json"
        VERBATIM
    )
    add_custom_target(spear_codegen ALL DEPENDS "${SPEAR_GEN_HEADER}")

    add_library(xeno_spear_v3 SHARED
        core/bf16/xeno_bf16_v3.c
        core/bf16/xeno_tans11_storage.c
        core/bf16/xeno_loopkv_v2.c
    )
    add_dependencies(xeno_spear_v3 spear_codegen)
    target_include_directories(xeno_spear_v3 PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/core/bf16"
        "${CMAKE_CURRENT_SOURCE_DIR}/xenocc/include"
        "${SPEAR_GEN_DIR}"
    )
    target_link_libraries(xeno_spear_v3 PRIVATE xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(xeno_spear_v3 PRIVATE OpenMP::OpenMP_C)
    endif()
    list(APPEND XENO_INSTALL_TARGETS xeno_spear_v3)
endif()

# =============================================================================
# 2B. Wave 3A Verifiable Deterministic Numerics Library: xeno_exact (Portable/NEON/AVX2)
# =============================================================================
add_library(xeno_exact SHARED
    core/exact/xeno_exact.c
)
target_include_directories(xeno_exact PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/exact"
)
target_link_libraries(xeno_exact PRIVATE xeno_compile_opts)
if(XENO_HAS_OPENMP)
    target_link_libraries(xeno_exact PRIVATE OpenMP::OpenMP_C)
endif()

# =============================================================================
# 2C. XPv4 Exact Retrieval & Codex v8.0 (Portable/NEON/AVX2)
# =============================================================================
add_library(xeno_xpv4_codex SHARED
    core/xpv4/xeno_xpv4.c
    core/xpv4/xeno_xpv4_scale.c
)
target_include_directories(xeno_xpv4_codex PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/xpv4"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/bf16"
)
target_link_libraries(xeno_xpv4_codex PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(xeno_xpv4_codex PRIVATE -ffp-contract=off)
endif()
if(XENO_HAS_OPENMP)
    target_link_libraries(xeno_xpv4_codex PRIVATE OpenMP::OpenMP_C)
endif()

# =============================================================================
# 2D. VocabHorizon Certified LM-Head Engine & xeno_core BF16 Codec (NEON/AVX2/Scalar)
# =============================================================================
add_library(xeno_vocab_horizon SHARED
    core/xeno_vocab_horizon_dll.c
)
target_include_directories(xeno_vocab_horizon PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core"
)
target_link_libraries(xeno_vocab_horizon PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(xeno_vocab_horizon PRIVATE -ffp-contract=off)
endif()
if(XENO_HAS_OPENMP)
    target_link_libraries(xeno_vocab_horizon PRIVATE OpenMP::OpenMP_C)
endif()

if(NOT MSVC)
    add_library(xeno_core SHARED
        core/xeno_core_dll.c
    )
    target_include_directories(xeno_core PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/core"
    )
    target_link_libraries(xeno_core PRIVATE xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(xeno_core PRIVATE OpenMP::OpenMP_C)
    endif()
    list(APPEND XENO_INSTALL_TARGETS xeno_core)
endif()

set(XENO_PY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/xenocodec")
if(TARGET xeno_spear_v3)
    add_custom_command(TARGET xeno_spear_v3 POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${XENO_PY_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:xeno_spear_v3>"
                "${XENO_PY_DIR}/$<TARGET_FILE_NAME:xeno_spear_v3>"
    )
endif()

install(TARGETS ${XENO_INSTALL_TARGETS}
    LIBRARY DESTINATION xenocodec
    RUNTIME DESTINATION xenocodec
)

# =============================================================================
# 3. CTest Parity, Container, Fuzzing, ISA Dispatch, v0.9 Jewels & Exact Suites
# =============================================================================
include(CTest)

if(XENO_X86_SIMD)
    add_executable(test_codegen_parity
        xenocc/tests/test_codegen_parity.c
    )
    add_dependencies(test_codegen_parity spear_codegen)
    target_include_directories(test_codegen_parity PRIVATE "${SPEAR_GEN_DIR}")
    target_link_libraries(test_codegen_parity PRIVATE xeno_compile_opts)
    add_test(NAME spear_codegen_parity COMMAND test_codegen_parity)

    add_executable(test_xeno_mmap_fuzz
        tests/test_xeno_mmap_fuzz.c
    )
    target_link_libraries(test_xeno_mmap_fuzz PRIVATE xeno_spear_v3 xeno_compile_opts)
    add_test(NAME xeno_mmap_fuzz_5054 COMMAND test_xeno_mmap_fuzz)

    add_executable(test_isa_dispatch
        tests/test_isa_dispatch.c
    )
    target_link_libraries(test_isa_dispatch PRIVATE xeno_spear_v3 xeno_compile_opts)
    add_test(NAME xeno_isa_dispatch_parity COMMAND test_isa_dispatch --ci)

    add_executable(test_v4_frontier_api
        tests/test_v4_frontier_api.c
    )
    target_link_libraries(test_v4_frontier_api PRIVATE xeno_spear_v3 xeno_compile_opts)
    add_test(NAME v4_frontier_api_tests COMMAND test_v4_frontier_api)

    add_executable(test_v9_jewels
        tests/test_v9_jewels.c
    )
    target_link_libraries(test_v9_jewels PRIVATE xeno_spear_v3 xeno_compile_opts)
    add_test(NAME v9_math_jewels_wave1_wave2 COMMAND test_v9_jewels)
endif()

add_executable(test_xeno_exact
    tests/test_xeno_exact.c
)
target_link_libraries(test_xeno_exact PRIVATE xeno_exact xeno_compile_opts)
add_test(NAME v9_xeno_exact_wave3 COMMAND test_xeno_exact)

add_executable(test_xpv4_codex_v8
    tests/test_xpv4_codex_v8.c
)
target_link_libraries(test_xpv4_codex_v8 PRIVATE xeno_xpv4_codex xeno_compile_opts)
add_test(NAME xpv4_codex_v8_verification COMMAND test_xpv4_codex_v8)

add_executable(test_xpv4_unprecedented
    tests/test_xpv4_unprecedented.c
)
target_link_libraries(test_xpv4_unprecedented PRIVATE xeno_xpv4_codex xeno_compile_opts)
add_test(NAME xpv4_unprecedented_engines COMMAND test_xpv4_unprecedented)

add_executable(test_xpv4_simd_parity
    tests/test_xpv4_simd_parity.c
)
target_link_libraries(test_xpv4_simd_parity PRIVATE xeno_xpv4_codex xeno_compile_opts)
add_test(NAME xpv4_simd_parity_m17 COMMAND test_xpv4_simd_parity)

# Header-only INT8 pre-filter exactness test (core/xeno_xpv4.h)
add_executable(test_topk_i8
    tests/test_topk_i8.c
)
target_include_directories(test_topk_i8 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_topk_i8 PRIVATE xeno_compile_opts)
if(XENO_HAS_OPENMP)
    target_link_libraries(test_topk_i8 PRIVATE OpenMP::OpenMP_C)
endif()
add_test(NAME xpv4_topk_i8_exactness COMMAND test_topk_i8)

# Header-only out-of-core mmap + INT8 persistence test (core/xeno_xpv4_mmap.h)
add_executable(test_xpv4_mmap
    tests/test_xpv4_mmap.c
)
target_include_directories(test_xpv4_mmap PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_xpv4_mmap PRIVATE xeno_compile_opts)
if(XENO_HAS_OPENMP)
    target_link_libraries(test_xpv4_mmap PRIVATE OpenMP::OpenMP_C)
endif()
add_test(NAME xpv4_mmap_parity COMMAND test_xpv4_mmap)

# Header-only DFlash2 speculative tree engine test (core/xeno_dflash_tree.h)
add_executable(test_dflash_tree
    tests/test_dflash_tree.c
)
target_include_directories(test_dflash_tree PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_dflash_tree PRIVATE xeno_compile_opts)
add_test(NAME dflash_tree_falsification COMMAND test_dflash_tree)

# Header-only DeepSeek-V4.1 algorithmic jewels test (core/xeno_ds41_jewels.h)
add_executable(test_ds41_jewels
    tests/test_ds41_jewels.c
)
target_include_directories(test_ds41_jewels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_ds41_jewels PRIVATE xeno_compile_opts)
add_test(NAME ds41_jewels_verification COMMAND test_ds41_jewels)

# Header-only SimpleLoop looped-LLM runtime engine test (core/xeno_loop_engine.h)
add_executable(test_loop_engine
    tests/test_loop_engine.c
)
target_include_directories(test_loop_engine PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_loop_engine PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_loop_engine PRIVATE -ffp-contract=off)
endif()
add_test(NAME loop_engine_verification COMMAND test_loop_engine)

# XENO-HKV L4 Cold KV Archive, Sound Box-Bound B&B, Zero-State L1-Exit Gate
add_executable(test_hkv_l4
    tests/test_hkv_l4.c
)
target_include_directories(test_hkv_l4 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_hkv_l4 PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_hkv_l4 PRIVATE -ffp-contract=off)
endif()
add_test(NAME hkv_l4_verification COMMAND test_hkv_l4)

# Clean-room LastKV primitives & zero-copy shared_v online-softmax merge
add_executable(test_lastkv
    tests/test_lastkv.c
)
target_include_directories(test_lastkv PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_lastkv PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_lastkv PRIVATE -ffp-contract=off)
endif()
add_test(NAME lastkv_verification COMMAND test_lastkv)

# Fused C99 AVX2+OpenMP GatedDeltaNet single-token decode & Qwen3.5 RMSNorm(1+w)
add_executable(test_deltanet
    tests/test_deltanet.c
)
target_include_directories(test_deltanet PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_deltanet PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_deltanet PRIVATE -ffp-contract=off)
endif()
if(XENO_HAS_OPENMP)
    target_link_libraries(test_deltanet PRIVATE OpenMP::OpenMP_C)
endif()
add_test(NAME deltanet_verification COMMAND test_deltanet)

# Header-only FITQ 2.0 (fq0p5..fq6) C99/AVX2 decoder, A8, GEMV & CPU encoder test (core/xeno_fitq2.h)
add_executable(test_fitq2
    tests/test_fitq2.c
)
target_include_directories(test_fitq2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_fitq2 PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_fitq2 PRIVATE -ffp-contract=off)
endif()
add_test(NAME fitq2_v2_verification COMMAND test_fitq2)

# Host-emulation parity test for FITQ 2.0 CUDA device math (core/cuda/xeno_fitq2_cuda_math.cuh)
add_executable(test_fitq2_cuda_math
    tests/test_fitq2_cuda_math.c
)
target_include_directories(test_fitq2_cuda_math PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_fitq2_cuda_math PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_fitq2_cuda_math PRIVATE -ffp-contract=off)
endif()
add_test(NAME fitq2_cuda_math_emul COMMAND test_fitq2_cuda_math)

if(NOT MSVC)
    # libFuzzer / standalone C99 fuzz harness (core/xeno_xpv4_mmap.h + core/xeno_cross.h)
    add_executable(fuzz_xeno
        tests/fuzz_xeno.c
    )
    target_compile_definitions(fuzz_xeno PRIVATE FUZZ_STANDALONE=1)
    target_include_directories(fuzz_xeno PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
    target_link_libraries(fuzz_xeno PRIVATE xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(fuzz_xeno PRIVATE OpenMP::OpenMP_C)
    endif()
    add_test(NAME xeno_fuzz_standalone COMMAND fuzz_xeno)

    add_executable(test_neon_parity
        tests/test_neon_parity.c
    )
    target_include_directories(test_neon_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
    target_link_libraries(test_neon_parity PRIVATE xeno_compile_opts)
    target_compile_options(test_neon_parity PRIVATE -ffp-contract=off)
    if(XENO_HAS_OPENMP)
        target_link_libraries(test_neon_parity PRIVATE OpenMP::OpenMP_C)
    endif()
    add_test(NAME xeno_neon_simd_parity COMMAND test_neon_parity)
endif()

if(XENO_X86_SIMD)
    add_test(
        NAME v6_mcp_xenocc_bridge
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/xenocc/codegen/mcp_xenocc_bridge.py"
    )
    set_tests_properties(v6_mcp_xenocc_bridge PROPERTIES
        ENVIRONMENT "CC=${CMAKE_C_COMPILER}"
    )
endif()

# =============================================================================
# 4. v3 Combos & v4–v6 Breakthrough Benchmarks
# =============================================================================
if(XENO_BUILD_BENCHMARKS AND XENO_X86_SIMD)
    # --- v3 Combos ---
    add_executable(combo1_ffn_full
        usecases/part3/llm_edge/combo1_ffn_full.c
    )
    target_link_libraries(combo1_ffn_full PRIVATE xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(combo1_ffn_full PRIVATE OpenMP::OpenMP_C)
    endif()
    add_test(NAME combo1_ffn_bitexact COMMAND combo1_ffn_full --ci)

    add_executable(combo2_fintech_v3
        usecases/part3/fintech_hft/combo2_fintech_v3.c
    )
    target_link_libraries(combo2_fintech_v3 PRIVATE xeno_compile_opts)
    add_test(NAME combo2_fintech_bitexact COMMAND combo2_fintech_v3 --ci)

    add_executable(combo3_symbolic_residual
        usecases/part3/symbolic_physics/combo3_symbolic_residual.c
    )
    target_link_libraries(combo3_symbolic_residual PRIVATE xeno_compile_opts)
    add_test(NAME combo3_physics_bitexact COMMAND combo3_symbolic_residual)

    # --- v4 Breakthroughs ---
    add_executable(bench_fused_adamw_repack
        benchmarks/spear/bench_fused_adamw_repack.c
    )
    target_link_libraries(bench_fused_adamw_repack PRIVATE xeno_spear_v3 xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(bench_fused_adamw_repack PRIVATE OpenMP::OpenMP_C)
    endif()
    add_test(NAME v4_fused_adamw_repack COMMAND bench_fused_adamw_repack --ci)

    add_executable(bench_kv_cache_xeno
        benchmarks/spear/bench_kv_cache_xeno.c
    )
    target_include_directories(bench_kv_cache_xeno PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/bf16")
    target_link_libraries(bench_kv_cache_xeno PRIVATE xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(bench_kv_cache_xeno PRIVATE OpenMP::OpenMP_C)
    endif()
    add_test(NAME v4_kv_cache_attention COMMAND bench_kv_cache_xeno --ci)

    add_executable(bench_hft_fused_tail
        benchmarks/spear/bench_hft_fused_tail.c
    )
    target_include_directories(bench_hft_fused_tail PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/bf16")
    target_link_libraries(bench_hft_fused_tail PRIVATE xeno_compile_opts)
    add_test(NAME v4_hft_fused_tail COMMAND bench_hft_fused_tail)

    # --- XPv4 native CPU benchmark + microbenchmarks ---
    # bench_xpv4_cpu includes core/xeno_xpv4.h (the header with XENO_XPV4_CHUNK)
    # and links the xpv4 engine shared library.
    add_executable(bench_xpv4_cpu
        benchmarks/bench_xpv4_cpu.c
    )
    target_include_directories(bench_xpv4_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
    target_link_libraries(bench_xpv4_cpu PRIVATE xeno_xpv4_codex xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(bench_xpv4_cpu PRIVATE OpenMP::OpenMP_C)
    endif()

    add_executable(bench_eval_chunk
        benchmarks/bench_eval_chunk.c
    )
    target_include_directories(bench_eval_chunk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
    target_link_libraries(bench_eval_chunk PRIVATE xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(bench_eval_chunk PRIVATE OpenMP::OpenMP_C)
    endif()

    # exits non-zero on an exactness failure, so it doubles as a ctest check
    add_executable(bench_int8_prefilter
        benchmarks/bench_int8_prefilter.c
    )
    target_link_libraries(bench_int8_prefilter PRIVATE xeno_compile_opts)
    if(XENO_HAS_OPENMP)
        target_link_libraries(bench_int8_prefilter PRIVATE OpenMP::OpenMP_C)
    endif()
    add_test(NAME xpv4_int8_prefilter_exact COMMAND bench_int8_prefilter)

    # --- v5 Next Steps ---
    add_executable(bench_progressive_tiers
        benchmarks/spear/bench_progressive_tiers.c
    )
    target_include_directories(bench_progressive_tiers PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/bf16")
    target_link_libraries(bench_progressive_tiers PRIVATE xeno_compile_opts)
    add_test(NAME v5_progressive_tiers COMMAND bench_progressive_tiers)

    add_executable(bench_spear_norms
        benchmarks/spear/bench_spear_norms.c
    )
    target_link_libraries(bench_spear_norms PRIVATE xeno_spear_v3 xeno_compile_opts)
    add_test(NAME v5_spear_norms_parity COMMAND bench_spear_norms --ci)

    # --- v6 Complete ---
    add_executable(bench_neural_git_3dgs
        benchmarks/spear/bench_neural_git_3dgs.c
    )
    target_include_directories(bench_neural_git_3dgs PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/bf16")
    target_link_libraries(bench_neural_git_3dgs PRIVATE xeno_compile_opts)
    add_test(NAME v6_neural_git_3dgs COMMAND bench_neural_git_3dgs)

    add_executable(bench_autotune_cache
        benchmarks/spear/bench_autotune_cache.c
    )
    target_include_directories(bench_autotune_cache PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/bf16")
    target_link_libraries(bench_autotune_cache PRIVATE xeno_compile_opts)
    add_test(NAME v6_autotune_cache COMMAND bench_autotune_cache --ci)

    # --- 2026 Frontier Architectures Synergy Suite ---
    add_executable(bench_frontier_2026
        benchmarks/frontier/bench_frontier_2026.c
    )
    target_link_libraries(bench_frontier_2026 PRIVATE xeno_spear_v3 xeno_compile_opts)
    add_test(NAME frontier_2026_synergies COMMAND bench_frontier_2026 --ci)

    add_executable(bench_loopmax_xeno
        benchmarks/frontier/bench_loopmax_xeno.c
    )
    target_link_libraries(bench_loopmax_xeno PRIVATE xeno_spear_v3 xeno_compile_opts)
    add_test(NAME frontier_loopmax_xeno COMMAND bench_loopmax_xeno --ci)
endif()

# =============================================================================
# XNF8 (XENO-FP8): Lossless FP8 E4M3 + UE8M0 codec & sector-aligned container
# Portable across x86_64 and aarch64 (NEON + scalar C99)
# =============================================================================
if(NOT MSVC)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads REQUIRED)
    add_library(xeno_fp8 SHARED core/xeno_fp8.c)
    target_include_directories(xeno_fp8 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/core")
    target_link_libraries(xeno_fp8 PRIVATE xeno_compile_opts Threads::Threads)
    if(MINGW)
        target_link_libraries(xeno_fp8 PRIVATE pthread)
    endif()

    add_executable(xeno-xnf8 cli/xeno_xnf8.c)
    target_link_libraries(xeno-xnf8 PRIVATE xeno_fp8 xeno_compile_opts Threads::Threads)
    if(MINGW)
        target_link_libraries(xeno-xnf8 PRIVATE pthread)
    endif()

    add_executable(test_xnf8 tests/test_xnf8.c)
    target_link_libraries(test_xnf8 PRIVATE xeno_fp8 xeno_compile_opts Threads::Threads)
    if(MINGW)
        target_link_libraries(test_xnf8 PRIVATE pthread)
    endif()
    add_test(NAME xnf8_lossless_fp8_ue8m0 COMMAND test_xnf8)

    add_executable(test_engram_async tests/test_engram_async.c)
    target_link_libraries(test_engram_async PRIVATE xeno_fp8 xeno_compile_opts Threads::Threads)
    if(MINGW)
        target_link_libraries(test_engram_async PRIVATE pthread)
    endif()
    add_test(NAME xeno_engram_async_lanes COMMAND test_engram_async)
endif()

# Certified interval B&B filter & exact-window learned CDF index (bahira/superspear@5956f33)
add_executable(test_spear_certified tests/test_spear_certified.c)
target_include_directories(test_spear_certified PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_spear_certified PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_spear_certified PRIVATE -ffp-contract=off)
endif()
add_test(NAME xeno_spear_certified_primitives COMMAND test_spear_certified)

# Clean-room SplitZip BF16/FP8, AdaCode, ZipFusion slab pool & fused Nibble-12b attention
add_library(xeno_zipkv SHARED core/xeno_zipkv_dll.c)
target_include_directories(xeno_zipkv PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(xeno_zipkv PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(xeno_zipkv PRIVATE -ffp-contract=off)
endif()

add_executable(test_zipkv tests/test_zipkv.c)
target_include_directories(test_zipkv PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_zipkv PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_zipkv PRIVATE -ffp-contract=off)
endif()
add_test(NAME xeno_zipkv_bitexact_synergy COMMAND test_zipkv)

# 5-repo ecosystem synergies S1-S4 (THERMO-ATTN-CERT, Q2-H8-HADAMARD, OMEGA-DYADIC-ENVELOPE, DPCM8/SAR)
add_executable(test_ecosystem_synergies tests/test_ecosystem_synergies.c)
target_include_directories(test_ecosystem_synergies PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_ecosystem_synergies PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_ecosystem_synergies PRIVATE -ffp-contract=off)
endif()
add_test(NAME xeno_ecosystem_synergies COMMAND test_ecosystem_synergies)

# Pre-RoPE Gauge, Identity-A Value Centering, Block-64 Partial-RoPE FWHT, Q3-GAUSS & XGV1
add_executable(test_kv_gauge tests/test_kv_gauge.c)
target_include_directories(test_kv_gauge PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_kv_gauge PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_kv_gauge PRIVATE -ffp-contract=off)
endif()
add_test(NAME xeno_kv_gauge COMMAND test_kv_gauge)

# Dyadic-KV: Binary-Carry Forest + Pi_B-Split Sound RoPE Bounds + Certified Cumulant Gate
add_executable(test_dyadic_kv tests/test_dyadic_kv.c)
target_include_directories(test_dyadic_kv PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_dyadic_kv PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_dyadic_kv PRIVATE -ffp-contract=off)
endif()
add_test(NAME xeno_dyadic_kv COMMAND test_dyadic_kv)

# Clean-room CPU runtime: cgroup/affinity auto-tuner, inward-page NUMA arena, drafter shortlist, 4-row GEMV
add_executable(test_cpu_runtime tests/test_cpu_runtime.c)
target_include_directories(test_cpu_runtime PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_cpu_runtime PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_cpu_runtime PRIVATE -ffp-contract=off)
endif()
if(XENO_HAS_OPENMP)
    target_link_libraries(test_cpu_runtime PRIVATE OpenMP::OpenMP_C)
endif()
add_test(NAME xeno_cpu_runtime COMMAND test_cpu_runtime)

# Certified parametric Affine & Non-Convex Quadratic Dinkelbach engine (core/xeno_dinkelbach_quad.h)
add_executable(test_dinkelbach_quad tests/test_dinkelbach_quad.c)
target_include_directories(test_dinkelbach_quad PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(test_dinkelbach_quad PRIVATE xeno_compile_opts)
if(NOT MSVC)
    target_compile_options(test_dinkelbach_quad PRIVATE -ffp-contract=off)
endif()
add_test(NAME xeno_dinkelbach_quad COMMAND test_dinkelbach_quad)
