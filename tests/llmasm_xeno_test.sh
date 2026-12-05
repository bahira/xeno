#!/usr/bin/env bash
# llmasm_xeno_test.sh — intégration XENO dans llm.asm/00-engine, de bout en bout, sans GPU.
#
#   * décodeur v7 NASM (osfs/asm/xeno_v7_dec_nasm.asm) bit-exact vs C
#   * xeno_unwrap.asm : géométries, mode limite, corruption, fuzz (harnais C)
#   * llm.asm @ LLMASM_REV + integrations/llm.asm/llm.asm-xeno.patch :
#       - non-régression : tests CPU upstream (loader GGUF, CLI)
#       - BF16 GGUF == F32 GGUF, XNF2 == BF16 (images GPU natives octet par octet)
#       - CLI inspect / vram-plan / run sur conteneur XNF2
#       - binaire moteur complet asm-llm-gpu : lien statique, zéro INTERP
#
# Variables : NASM (défaut : nasm du PATH, sinon compilé via integrations/llm.asm/build_nasm.sh)
#             LLMASM_DIR (checkout existant, sinon clone épinglé dans un dossier temporaire)
#             FUZZ (itérations du fuzz xeno_unwrap, défaut 600)
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
LLMASM_REV=cb3d23cc96f0e5e1274bc9c92691125b34b912f4
FUZZ="${FUZZ:-600}"
pass=0; fail=0
ok()  { echo "  ✅ $1"; pass=$((pass+1)); }
# CI : chaque échec devient aussi une annotation GitHub (lisible via l'API, sans le log brut)
gha(){ [ -n "${GITHUB_ACTIONS:-}" ] && printf '::error title=%s::%s\n' "$(basename "$0")" "$(printf '%s' "$*" | head -c 900 | sed 's/%/%25/g' | tr '\n' ' ')"; return 0; }
ko()  { echo "  ❌ $1"; fail=$((fail+1)); gha "$1"; }
step() { local name="$1"; shift; local log; log="$(mktemp)"
         if "$@" >"$log" 2>&1; then ok "$name — $(tail -1 "$log")"; else ko "$name"; tail -25 "$log" | sed 's/^/     /'; fi
         rm -f "$log"; }

W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT

# --- NASM -------------------------------------------------------------------------------
NASM="${NASM:-$(command -v nasm || true)}"
if [ -z "$NASM" ]; then
    echo "nasm absent : compilation depuis les sources (integrations/llm.asm/build_nasm.sh)"
    integrations/llm.asm/build_nasm.sh "$W/nasm" >/dev/null 2>&1 && NASM="$W/nasm/bin/nasm" || { echo "échec build nasm"; exit 1; }
fi
export PATH="$(dirname "$NASM"):$PATH"
echo "== NASM : $("$NASM" -v)"

# --- outils XENO --------------------------------------------------------------------------
CFL="-O2 -march=native -mavx2 -mbmi2 -mfma"
gcc $CFL -fopenmp osfs/xenofs_pack.c -o "$W/xenofs_pack" -lm || exit 1
"$NASM" -Werror -f elf64 osfs/asm/xeno_v7_dec_nasm.asm -o "$W/v7.o" || exit 1
"$NASM" -Werror -f elf64 integrations/llm.asm/xeno_unwrap.asm -o "$W/xu.o" || exit 1
gcc -O2 -mavx2 -mbmi2 osfs/asm/test_v7_dec.c "$W/v7.o" -o "$W/test_v7_nasm" -lm || exit 1
gcc -O2 integrations/llm.asm/test_unwrap.c "$W/xu.o" "$W/v7.o" -o "$W/test_unwrap" || exit 1

echo "== XENO NASM"
step "décodeur v7 NASM bit-exact" sh -c "'$W/test_v7_nasm' | grep -q 'BIT-EXACT' && '$W/test_v7_nasm' | tail -1"
step "xeno_unwrap (géométries, limite, corruption, fuzz $FUZZ)" python3 integrations/llm.asm/test_unwrap.py "$W/test_unwrap" "$W/xenofs_pack" "$FUZZ"

# --- llm.asm ------------------------------------------------------------------------------
if [ -n "${LLMASM_DIR:-}" ]; then L="$LLMASM_DIR"; else
    L="$W/llm.asm"
    git init -q "$L" && git -C "$L" remote add origin https://github.com/alesha-pro/llm.asm.git &&
    git -C "$L" fetch -q --depth 1 origin "$LLMASM_REV" && git -C "$L" checkout -q FETCH_HEAD || { echo "clone llm.asm impossible"; exit 1; }
fi
echo "== llm.asm @ $(git -C "$L" rev-parse --short HEAD) + patch XENO"
step "apply.sh" integrations/llm.asm/apply.sh "$L"
D="$L/00-engine/kernels/sm86/dense"; C="$L/00-engine/runtime/cli"
step "upstream : tests CPU loader GGUF (non-régression)" make -s --no-print-directory -C "$D" test-gguf-cpu
step "upstream : tests CLI (non-régression)" make -s --no-print-directory -C "$C" test
step "BF16 == F32, XNF2 == BF16 (images natives)" python3 "$D/test_xeno_gguf.py" "$D/build/test_gguf_loader" "$W/xenofs_pack"
step "CLI inspect / vram-plan / run sur XNF2" python3 "$D/test_xeno_cli.py" "$C/build/llm-asm" "$W/xenofs_pack"
step "moteur asm-llm-gpu complet (statique, zéro INTERP)" sh -c "make -C '$D' all >/dev/null && ! readelf -lW '$D/build/asm-llm-gpu' | grep -q INTERP && ls -l '$D/build/asm-llm-gpu' | awk '{print \$5\" o, ELF statique\"}'"

echo "== $pass ok / $fail échec(s)"
[ "$fail" -eq 0 ]
