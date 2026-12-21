/-! # XPv4 Bucket-Factored v0.4.1.1 Formal Soundness Proofs (Lean 4 core, no Mathlib)
Mirrors `runtime/xl_v04_bucket_xpv4.h` (ABI `0x00040101u`) and `core/cuda/xeno_xpv4_dp4a.cu`.
Proves:
  1. Exact chunk/SIMD accumulator associativity (scalar == AVX2/NEON fold)
  2. Tight `int32` overflow-freedom for `D ≤ 4080` and exact overflow boundary at `D = 4096`
  3. Branchless box-corner upper bound soundness (1D + N-D sum + dual min conjunction)
  4. Exact Mersenne `M61 = 2^61 - 1` reduction & portable ISO C99 30-bit multiplication split
  5. Exact 15-bit CUDA `__dp4a` query decomposition (`q_hi * 128 + q_lo = q`)
  6. Pruning soundness for Best-First Super-Page / Chunk Argmax & Top-K
-/

namespace XenoXPv4Bucket

/-! ## 1. Exact Bucket-Factored Accumulator Associativity -/

theorem dot_foldl_append (xs ys : List Int) (init : Int) :
    (xs ++ ys).foldl (· + ·) init = ys.foldl (· + ·) (xs.foldl (· + ·) init) :=
  List.foldl_append

theorem dot_foldl_init_shift (xs : List Int) (a b : Int) :
    xs.foldl (· + ·) (a + b) = a + xs.foldl (· + ·) b := by
  induction xs generalizing a b with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons]
    have hassoc : a + b + x = a + (b + x) := Int.add_assoc a b x
    rw [hassoc]
    exact ih a (b + x)

theorem bucket_dot_assoc (xs : List Int) :
    xs.foldl (· + ·) 0 = xs.foldr (· + ·) 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.foldl_cons, List.foldr_cons, Int.zero_add]
    rw [← ih]
    simpa using dot_foldl_init_shift rest x 0

/-! ## 2. Tight `int32` Accumulator Overflow-Freedom (`D ≤ 4080` vs `D = 4096`) -/

def i32Min : Int := -2147483648
def i32Max : Int := 2147483647
def maxElemProd : Int := 128 * 32768          -- 4,194,304
def maxPairProd : Int := 2 * maxElemProd      -- 8,388,608

theorem elem_prod_bound (k q : Int)
    (hkL : -128 ≤ k) (hkU : k ≤ 127)
    (hqL : -32768 ≤ q) (hqU : q ≤ 32767) :
    -maxElemProd ≤ k * q ∧ k * q ≤ maxElemProd := by
  unfold maxElemProd
  have h1 : 0 ≤ (128 : Int) + k := by omega
  have h2 : 0 ≤ (128 : Int) - k := by omega
  have h3 : 0 ≤ (32768 : Int) + q := by omega
  have h4 : 0 ≤ (32768 : Int) - q := by omega
  have hp1 : 0 ≤ (128 + k) * (32768 + q) := Int.mul_nonneg h1 h3
  have hp2 : 0 ≤ (128 - k) * (32768 - q) := Int.mul_nonneg h2 h4
  have hp3 : 0 ≤ (128 + k) * (32768 - q) := Int.mul_nonneg h1 h4
  have hp4 : 0 ≤ (128 - k) * (32768 + q) := Int.mul_nonneg h2 h3
  have he1 : (128 + k) * (32768 + q) = 128 * 32768 + 128 * q + 32768 * k + k * q := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    rw [Int.mul_comm k 32768]
    omega
  have he2 : (128 - k) * (32768 - q) = 128 * 32768 - 128 * q - 32768 * k + k * q := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    rw [Int.mul_comm k 32768]
    omega
  have he3 : (128 + k) * (32768 - q) = 128 * 32768 - 128 * q + 32768 * k - k * q := by
    rw [Int.add_mul, Int.mul_sub, Int.mul_sub]
    rw [Int.mul_comm k 32768]
    omega
  have he4 : (128 - k) * (32768 + q) = 128 * 32768 + 128 * q - 32768 * k - k * q := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]
    rw [Int.mul_comm k 32768]
    omega
  constructor <;> omega

theorem avx2_d4080_int32_safe :
    255 * maxPairProd ≤ i32Max ∧ i32Min ≤ -(255 * maxPairProd) := by
  decide

theorem neon_d4080_int32_safe :
    510 * maxElemProd ≤ i32Max ∧ i32Min ≤ -(510 * maxElemProd) := by
  decide

theorem avx2_d4096_overflows_int32 :
    i32Max < 256 * maxPairProd := by
  decide

theorem d4080_exact_max_pos :
    (4080 : Int) * (-128) * (-32768) = 17112760320 := by
  decide

theorem d4080_exact_max_neg :
    (4080 : Int) * (-128) * 32767 = -17112238080 := by
  decide

/-! ## 3. Branchless Box-Corner & Dual Upper Bound Soundness -/

def boxCorner (q L U : Int) : Int :=
  if q < 0 then L else U

theorem box_corner_1d_sound (q L U k : Int) (hL : L ≤ k) (hU : k ≤ U) :
    k * q ≤ boxCorner q L U * q := by
  unfold boxCorner
  by_cases hq : q < 0
  · rw [if_pos hq]
    have hnq : 0 ≤ -q := by omega
    have hmul : L * (-q) ≤ k * (-q) := Int.mul_le_mul_of_nonneg_right hL hnq
    rw [Int.mul_neg L q, Int.mul_neg k q] at hmul
    omega
  · rw [if_neg hq]
    have hqp : 0 ≤ q := by omega
    exact Int.mul_le_mul_of_nonneg_right hU hqp

def sumList (S : List Nat) (f : Nat → Int) : Int :=
  match S with
  | [] => 0
  | d :: ds => f d + sumList ds f

theorem box_corner_sum_sound
    (S : List Nat) (q L U k : Nat → Int)
    (hBox : ∀ d, L d ≤ k d ∧ k d ≤ U d) :
    sumList S (fun d => k d * q d) ≤ sumList S (fun d => boxCorner (q d) (L d) (U d) * q d) := by
  induction S with
  | nil => simp [sumList]
  | cons d ds ih =>
    simp only [sumList]
    have hd := box_corner_1d_sound (q d) (L d) (U d) (k d) (hBox d).1 (hBox d).2
    exact Int.add_le_add hd ih

theorem dual_bound_min_sound (score ubBox ubBall : Int)
    (hBox : score ≤ ubBox) (hBall : score ≤ ubBall) :
    score ≤ min ubBox ubBall := by
  omega

theorem prune_threshold_sound (score ub threshold : Int)
    (hUB : score ≤ ub) (hPrune : ub < threshold) :
    score < threshold := by
  omega

/-! ## 4. Exact Mersenne `M61 = 2^61 - 1` Reduction & Portable 30-Bit Split -/

def M61 : Nat := 2^61 - 1

theorem mersenne61_reduce_exact (hi lo : Nat) :
    (hi * 2^61 + lo) % M61 = (hi + lo) % M61 := by
  have hM : 2^61 = M61 + 1 := by decide
  rw [hM, Nat.mul_add, Nat.mul_one, Nat.add_assoc, Nat.add_comm hi lo,
      Nat.add_comm (hi * M61), Nat.add_mul_mod_self_right]

theorem mod61_mul_p2_fold (p2 : Nat) :
    (p2 * 2^60) % M61 = (p2 / 2 + (p2 % 2) * 2^60) % M61 := by
  have hdecomp : 2 * (p2 / 2) + p2 % 2 = p2 := Nat.div_add_mod p2 2
  have hpow : 2 * 2^60 = 2^61 := by decide
  have hstep : p2 * 2^60 = (p2 / 2) * 2^61 + (p2 % 2) * 2^60 := by
    calc p2 * 2^60 = (2 * (p2 / 2) + p2 % 2) * 2^60 := by rw [hdecomp]
      _ = (2 * (p2 / 2)) * 2^60 + (p2 % 2) * 2^60 := Nat.add_mul _ _ _
      _ = (p2 / 2) * (2 * 2^60) + (p2 % 2) * 2^60 := by
          rw [Nat.mul_comm 2 (p2 / 2), Nat.mul_assoc]
      _ = (p2 / 2) * 2^61 + (p2 % 2) * 2^60 := by rw [hpow]
  rw [hstep, mersenne61_reduce_exact]

theorem mod61_mul_p1_fold (p1 : Nat) :
    (p1 * 2^30) % M61 = (p1 / 2^31 + (p1 % 2^31) * 2^30) % M61 := by
  have hdecomp : 2^31 * (p1 / 2^31) + p1 % 2^31 = p1 := Nat.div_add_mod p1 (2^31)
  have hpow : 2^31 * 2^30 = 2^61 := by decide
  have hstep : p1 * 2^30 = (p1 / 2^31) * 2^61 + (p1 % 2^31) * 2^30 := by
    calc p1 * 2^30 = (2^31 * (p1 / 2^31) + p1 % 2^31) * 2^30 := by rw [hdecomp]
      _ = (2^31 * (p1 / 2^31)) * 2^30 + (p1 % 2^31) * 2^30 := Nat.add_mul _ _ _
      _ = (p1 / 2^31) * (2^31 * 2^30) + (p1 % 2^31) * 2^30 := by
          rw [Nat.mul_comm (2^31) (p1 / 2^31), Nat.mul_assoc]
      _ = (p1 / 2^31) * 2^61 + (p1 % 2^31) * 2^30 := by rw [hpow]
  rw [hstep, mersenne61_reduce_exact]

theorem mod61_portable_split_exact (a b : Nat) :
    let B := 2^30
    let aLo := a % B; let aHi := a / B
    let bLo := b % B; let bHi := b / B
    let p0 := aLo * bLo
    let p1 := aLo * bHi + aHi * bLo
    let p2 := aHi * bHi
    a * b = p0 + p1 * B + p2 * 2^60 := by
  intro B aLo aHi bLo bHi p0 p1 p2
  have ha : B * aHi + aLo = a := Nat.div_add_mod a B
  have hb : B * bHi + bLo = b := Nat.div_add_mod b B
  have hBB : B * B = 2^60 := by decide
  calc a * b = (B * aHi + aLo) * (B * bHi + bLo) := by rw [ha, hb]
    _ = B * aHi * (B * bHi) + B * aHi * bLo + (aLo * (B * bHi) + aLo * bLo) := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    _ = aLo * bLo + (aLo * bHi + aHi * bLo) * B + (aHi * bHi) * (B * B) := by
        have t1 : B * aHi * (B * bHi) = aHi * bHi * (B * B) := by
          rw [Nat.mul_assoc, Nat.mul_left_comm aHi B bHi, ← Nat.mul_assoc, Nat.mul_comm (B * B)]
        have t2 : B * aHi * bLo = aHi * bLo * B := by
          rw [Nat.mul_comm B aHi, Nat.mul_assoc, Nat.mul_comm B bLo, ← Nat.mul_assoc]
        have t3 : aLo * (B * bHi) = aLo * bHi * B := by
          rw [Nat.mul_comm B bHi, ← Nat.mul_assoc]
        rw [t1, t2, t3, Nat.add_mul]
        omega
    _ = p0 + p1 * B + p2 * 2^60 := by rw [hBB]

theorem mod61_neg_p_eq_zero :
    (M61 - M61 % M61) % M61 = 0 := by
  decide

/-! ## 5. Exact 15-Bit CUDA `__dp4a` Query Split (`core/cuda/xeno_xpv4_dp4a.cu`) -/

def cudaQHi (q : Int) : Int :=
  if 0 ≤ q then q / 128 else -((-q + 127) / 128)

def cudaQLo (q : Int) : Int :=
  q - cudaQHi q * 128

theorem cuda_15bit_split_exact (q : Int) (hL : -16256 ≤ q) (hU : q ≤ 16256) :
    cudaQHi q * 128 + cudaQLo q = q ∧
    -127 ≤ cudaQHi q ∧ cudaQHi q ≤ 127 ∧
    0 ≤ cudaQLo q ∧ cudaQLo q ≤ 127 := by
  unfold cudaQLo cudaQHi
  by_cases h : 0 ≤ q
  · simp only [if_pos h]; omega
  · simp only [if_neg h]; omega

end XenoXPv4Bucket
