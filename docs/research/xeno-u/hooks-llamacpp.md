# Hooks XENO dans llama.cpp : état et preuves

## Ce qui existe

`integrations/llama.cpp/` de `bahira/xeno` :
- **BF16** : `xeno_ggml_hook.c` + `xeno_bf16_ggml.patch` (ggml-cpu) - le hook qui fait
  75.75 % de RAM en décodant les poids BF16 dans `ggml_compute_forward_mul_mat`.
  Mesuré : `pp512` 0.97x, `tg128` **0.41x** (perd en décodage), 169/169 tenseurs exacts.
- **XPv4 CUDA** : `xeno_xpv4_cuda.cu/.cuh` + `xeno_xpv4_cuda.patch` (ggml-cuda) - élagage
  exact de la LM-head, opt-in `XENO_CUDA_XPV4=1`. **Jamais compilé avant le 18/12.**

## Fait le 18/12

1. **Patch XPv4 re-généré** contre llama.cpp actuel (`cb89278`) : `ggml_cuda_mul_mat` a
   déménagé de `ggml-cuda.cu` vers `mm.cu`, l'ancien patch ne s'appliquait plus.
   `git apply --check` passe ; le patch embarque aussi les sources du hook. La liste des
   sources CUDA de llama.cpp est un glob `*.cu`, aucun CMake à modifier.
2. **Workflow de compilation** `build-xeno-hooks.yml` (dispatchable) : clone llama.cpp,
   applique les deux patches (+ les sources BF16 copiées à côté), configure CUDA `sm_75`,
   compile `ggml-cuda` (le hook XPv4) puis `llama` (le hook BF16). nvcc compile sans GPU,
   donc c'est vérifiable sur un runner GitHub.
3. Obstacles rencontrés et corrigés, chacun documenté dans le workflow :
   - `actions/checkout` refuse un chemin hors workspace -> `git clone` ;
   - pas de CUDA sur l'image runner -> `apt-get install nvidia-cuda-toolkit` ;
   - le patch BF16 référence des sources qu'il faut copier (`xeno_ggml_hook.c`,
     `core/bf16/*.h/.c`) ;
   - GCC 13 casse nvcc (`amxtileintrin.h`), l'AVX512-BF16 du runner casse nvcc
     (`avx512bf16vlintrin.h`), clang >= 18 est refusé par CUDA 12 -> `gcc-12` comme
     compilateur hôte, AVX-512 désactivé, et le test compile **nos deux hooks seuls**
     (`nvcc -c` / `gcc -c`) au lieu de tout llama.cpp - c'est eux qu'on teste ;
   - `ggml_cuda_shfl_xor` a déménagé dans `common-reduce.cuh` (non inclus par le hook) ->
     remplacé par `__shfl_xor_sync` directement dans le hook, patch régénéré
     (`regen_xpv4_patch.py`).

## PREUVE (18/12) : les deux hooks compilent

Run CI vert `50361264807` (`build-xeno-hooks.yml`, commit `5a1146b`) contre llama.cpp
`cb89278` : `xeno_xpv4_cuda.o` produit par `nvcc -std=c++17 -O3 -arch=sm_75` et
`xeno_ggml_hook.o` par `gcc-12 -O3 -mavx2 -mfma -fopenmp`. C'est la première
compilation de ces sources hors notebook, et elle a trouvé un vrai bug
(`ggml_cuda_shfl_xor` déplacé).

## Ce qui reste

- Exécuter les hooks compilés sur T4 (`xeno_qwen4_xpv4_hook_t4.ipynb`) : avec vs sans
  `XENO_CUDA_XPV4=1`, tok/s et texte généré.
- Attendu honnêtement : le hook n'accélère que la LM-head d'un 35B MoE ; le gain global
  sera modeste. La mesure le dira.

## Rappel de verdict

Le hook BF16 perd en décodage CPU (0.41x) - il ne sert que la RAM. Le hook XPv4 vise la
vitesse sur la LM-head et n'a jamais été exécuté.
