/-! # XenoAlgebraicJewels — Machine-Checked Core Theorems (Lean 4 core, zero Mathlib)

Zero `sorry`, zero `axiom`, zero external dependencies. Mirrors `include/xeno_jewels.h`:
  1. Sign-safe outward rounding & BITBUCKET dual-bound monotonicity
  2. General-rank DISK_SVD spectral lower-bound admissibility & tightness
  3. Certified Dinkelbach parametric pruning soundness & optimality equivalence
  4. Certified SE(3) Z_2 double-cover MITM block-pair lower bound
  5. Algebraic core of Theorem 1 (SU(d) Z_d trace gap), SU(2) vanishing, & Z_4 invariance
  6. BF16 -> F_{2^61-1} exact integer scaling safety & Freivalds {0,1} miss witness
-/

namespace XenoAlgebraicJewels

/-! ## 1. Sign-Safe Outward Rounding & BITBUCKET Dual-Bound Monotonicity -/

theorem up_signsafe_ge (x eta delta : Int) (heta : 0 ≤ eta) (hdelta : 0 ≤ delta) :
    x ≤ x + (Int.natAbs x : Int) * eta + delta := by
  have habs : (0 : Int) ≤ (Int.natAbs x : Int) := by omega
  have hmul : 0 ≤ (Int.natAbs x : Int) * eta := Int.mul_nonneg habs heta
  omega

theorem down_signsafe_le (x eta delta : Int) (heta : 0 ≤ eta) (hdelta : 0 ≤ delta) :
    x - (Int.natAbs x : Int) * eta - delta ≤ x := by
  have habs : (0 : Int) ≤ (Int.natAbs x : Int) := by omega
  have hmul : 0 ≤ (Int.natAbs x : Int) * eta := Int.mul_nonneg habs heta
  omega

theorem bitbucket_dual_le_disagree (bm dis : Int) :
    min bm dis ≤ dis := by
  omega

theorem bitbucket_dual_le_bitmask (bm dis : Int) :
    min bm dis ≤ bm := by
  omega

theorem bitbucket_dual_le_linf (bm dis top_rh linf : Int)
    (h1 : dis ≤ top_rh) (h2 : top_rh ≤ linf) :
    min bm dis ≤ linf := by
  omega

theorem bitbucket_dual_admissible (score bm dis : Int)
    (hbm : score ≤ bm) (hdis : score ≤ dis) :
    score ≤ min bm dis := by
  omega

/-! ## 2. General-Rank DISK_SVD Admissibility & Tightness -/

theorem sq_mono_nonneg {a b : Int} (ha : 0 ≤ a) (hab : a ≤ b) :
    a * a ≤ b * b := by
  have hb : 0 ≤ b := Int.le_trans ha hab
  have h1 : a * a ≤ a * b := Int.mul_le_mul_of_nonneg_left hab ha
  have h2 : a * b ≤ b * b := Int.mul_le_mul_of_nonneg_right hab hb
  exact Int.le_trans h1 h2

structure LinearOpSpace (V W : Type) where
  subV : V → V → V
  normV : V → Int
  normW : W → Int
  apply : V → W
  normW_nonneg : ∀ w, 0 ≤ normW w
  rev_tri_apply : ∀ k mu, normW (apply mu) - normW (apply (subV k mu)) ≤ normW (apply k)
  op_submult : ∀ (smax : Int), 0 ≤ smax → ∀ k mu,
    normW (apply (subV k mu)) ≤ smax * normV (subV k mu)

theorem disk_svd_norm_lb {V W : Type} (S : LinearOpSpace V W)
    (k mu : V) (smax R : Int) (hs : 0 ≤ smax)
    (hBall : S.normV (S.subV k mu) ≤ R) :
    S.normW (S.apply mu) - smax * R ≤ S.normW (S.apply k) := by
  have hrev := S.rev_tri_apply k mu
  have hop := S.op_submult smax hs k mu
  have hmul : smax * S.normV (S.subV k mu) ≤ smax * R :=
    Int.mul_le_mul_of_nonneg_left hBall hs
  omega

theorem disk_svd_sq_lb {V W : Type} (S : LinearOpSpace V W)
    (k mu : V) (smax R : Int) (hs : 0 ≤ smax)
    (hBall : S.normV (S.subV k mu) ≤ R) :
    max 0 (S.normW (S.apply mu) - smax * R) * max 0 (S.normW (S.apply mu) - smax * R) ≤
    S.normW (S.apply k) * S.normW (S.apply k) := by
  have hlb := disk_svd_norm_lb S k mu smax R hs hBall
  have hnn := S.normW_nonneg (S.apply k)
  have hmax_nn : 0 ≤ max 0 (S.normW (S.apply mu) - smax * R) := by omega
  have hmax_le : max 0 (S.normW (S.apply mu) - smax * R) ≤ S.normW (S.apply k) := by omega
  exact sq_mono_nonneg hmax_nn hmax_le

theorem disk_svd_dominates_when_smax_le (v smax sumRowNorms R : Int)
    (hle : smax ≤ sumRowNorms) (hR : 0 ≤ R) :
    max 0 (v - sumRowNorms * R) ≤ max 0 (v - smax * R) := by
  have hmul : smax * R ≤ sumRowNorms * R := Int.mul_le_mul_of_nonneg_right hle hR
  omega

/-! ## 3. Certified Dinkelbach Parametric Pruning & Optimality Equivalence -/

theorem dinkelbach_block_prune_sound (num ub_num den lb_den lam best_h : Int)
    (hnum : num ≤ ub_num) (hden : lb_den ≤ den) (hlam : 0 ≤ lam)
    (hprune : ub_num - lam * lb_den < best_h) :
    num - lam * den < best_h := by
  have hmul : lam * lb_den ≤ lam * den := Int.mul_le_mul_of_nonneg_left hden hlam
  omega

theorem dinkelbach_fractional_equiv (num den lam : Int) :
    num - lam * den ≤ 0 ↔ num ≤ lam * den := by
  omega

theorem dinkelbach_zero_fn_guarantee (num ub_num den lb_den lam : Int)
    (hnum : num ≤ ub_num) (hden : lb_den ≤ den) (hlam : 0 ≤ lam)
    (hskip : ub_num - lam * lb_den ≤ 0) :
    num ≤ lam * den := by
  have hmul : lam * lb_den ≤ lam * den := Int.mul_le_mul_of_nonneg_left hden hlam
  omega

/-! ## 4. Certified SE(3) Z_2 Double-Cover MITM Block-Pair Lower Bound -/

structure SE3Metric (Q T : Type) where
  qMul : Q → Q → Q
  negQ : Q → Q
  qDistZ2 : Q → Q → Int
  tAdd : T → T → T
  rot : Q → T → T
  tDist : T → T → Int
  vNorm : T → Int
  qDist_nonneg : ∀ a b, 0 ≤ qDistZ2 a b
  qDist_symm : ∀ a b, qDistZ2 a b = qDistZ2 b a
  qDist_neg_self : ∀ q, qDistZ2 (negQ q) q = 0
  qDist_tri : ∀ a b c, qDistZ2 a c ≤ qDistZ2 a b + qDistZ2 b c
  qDist_biinv : ∀ a1 a2 b1 b2, qDistZ2 (qMul a1 b1) (qMul a2 b2) ≤ qDistZ2 a1 a2 + qDistZ2 b1 b2
  tDist_nonneg : ∀ a b, 0 ≤ tDist a b
  tDist_tri : ∀ a b c, tDist a c ≤ tDist a b + tDist b c
  tDist_add_rot_split : ∀ tA tB muA muB qA muQ tT,
    tDist (tAdd muA (rot muQ muB)) tT ≤
    tDist (tAdd tA (rot qA tB)) tT +
      (tDist tA muA + tDist tB muB + tDist (rot qA tB) (rot muQ tB))
  rot_lip : ∀ q1 q2 v, tDist (rot q1 v) (rot q2 v) ≤ 2 * qDistZ2 q1 q2 * vNorm v
  vNorm_nonneg : ∀ v, 0 ≤ vNorm v
  vNorm_tri : ∀ tB muB, vNorm tB ≤ vNorm muB + tDist tB muB

theorem se3_rot_lb {Q T : Type} (M : SE3Metric Q T)
    (qA muA qB muB qT : Q) (RqA RqB : Int)
    (hA : M.qDistZ2 qA muA ≤ RqA) (hB : M.qDistZ2 qB muB ≤ RqB) :
    max 0 (M.qDistZ2 (M.qMul muA muB) qT - RqA - RqB) ≤ M.qDistZ2 (M.qMul qA qB) qT := by
  have htri := M.qDist_tri (M.qMul muA muB) (M.qMul qA qB) qT
  have hbi := M.qDist_biinv muA qA muB qB
  have hsA := M.qDist_symm muA qA
  have hsB := M.qDist_symm muB qB
  have hnn := M.qDist_nonneg (M.qMul qA qB) qT
  omega

theorem se3_trans_lb {Q T : Type} (M : SE3Metric Q T)
    (tA muA tB muB tT : T) (qA muQ : Q) (RqA RtA RtB : Int)
    (hqA : M.qDistZ2 qA muQ ≤ RqA)
    (htA : M.tDist tA muA ≤ RtA)
    (htB : M.tDist tB muB ≤ RtB) :
    max 0 (M.tDist (M.tAdd muA (M.rot muQ muB)) tT - RtA - RtB - 2 * RqA * (M.vNorm muB + RtB)) ≤
    M.tDist (M.tAdd tA (M.rot qA tB)) tT := by
  have hsplit := M.tDist_add_rot_split tA tB muA muB qA muQ tT
  have hlip := M.rot_lip qA muQ tB
  have hv := M.vNorm_tri tB muB
  have h2q : 0 ≤ 2 * M.qDistZ2 qA muQ := by
    have := M.qDist_nonneg qA muQ
    omega
  have h1 : 2 * M.qDistZ2 qA muQ * M.vNorm tB ≤ 2 * M.qDistZ2 qA muQ * (M.vNorm muB + RtB) := by
    have hle : M.vNorm tB ≤ M.vNorm muB + RtB := by omega
    exact Int.mul_le_mul_of_nonneg_left hle h2q
  have hv_nn : 0 ≤ M.vNorm muB + RtB := by
    have hvn := M.vNorm_nonneg muB
    have htn := M.tDist_nonneg tB muB
    omega
  have h2 : 2 * M.qDistZ2 qA muQ * (M.vNorm muB + RtB) ≤ 2 * RqA * (M.vNorm muB + RtB) := by
    have hle : 2 * M.qDistZ2 qA muQ ≤ 2 * RqA := by omega
    exact Int.mul_le_mul_of_nonneg_right hle hv_nn
  have hnn := M.tDist_nonneg (M.tAdd tA (M.rot qA tB)) tT
  omega

theorem se3_mitm_combined_lb (dr_lb dr dt_lb dt w_t : Int)
    (hr : dr_lb ≤ dr) (ht : dt_lb ≤ dt) (hw : 0 ≤ w_t) :
    dr_lb + w_t * dt_lb ≤ dr + w_t * dt := by
  have hmul : w_t * dt_lb ≤ w_t * dt := Int.mul_le_mul_of_nonneg_left ht hw
  omega

/-! ## 5. Algebraic Core of Theorem 1 (SU(d) Z_d Trace Gap) & Z_4 Invariance -/

theorem trace_gap_algebraic_identity (a b r : Int)
    (h : r * r = a * a + b * b) :
    (r - a) * (r + a) = b * b := by
  have hexp : (r - a) * (r + a) = r * r + r * a - a * r - a * a := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]
    omega
  rw [hexp, Int.mul_comm a r]
  omega

theorem trace_gap_nonasymp_upper (a b r : Int)
    (_ha : 0 ≤ a) (har : a ≤ r) (h : r * r = a * a + b * b) :
    2 * a * (r - a) ≤ b * b := by
  have hid := trace_gap_algebraic_identity a b r h
  have hdiff_nn : 0 ≤ r - a := by omega
  have hle : 2 * a ≤ r + a := by omega
  have hmul : (r - a) * (2 * a) ≤ (r - a) * (r + a) :=
    Int.mul_le_mul_of_nonneg_left hle hdiff_nn
  rw [Int.mul_comm (r - a) (2 * a)] at hmul
  omega

theorem su2_real_trace_zero_gap (a r : Int)
    (ha : 0 ≤ a) (hr : 0 ≤ r) (h : r * r = a * a) :
    r - a = 0 := by
  have hsum : r * r = a * a + 0 * 0 := by
    simp [h]
  have hid := trace_gap_algebraic_identity a 0 r hsum
  simp only [Int.mul_zero] at hid
  rcases Int.mul_eq_zero.mp hid with h1 | h2
  · exact h1
  · omega

def z4Overlap (re im : Int) : Nat :=
  max (Int.natAbs re) (Int.natAbs im)

theorem z4_overlap_invariant_mul_i (re im : Int) :
    z4Overlap (-im) re = z4Overlap re im := by
  unfold z4Overlap
  have h1 : Int.natAbs (-im) = Int.natAbs im := Int.natAbs_neg im
  rw [h1]
  omega

theorem z4_overlap_invariant_neg (re im : Int) :
    z4Overlap (-re) (-im) = z4Overlap re im := by
  unfold z4Overlap
  rw [Int.natAbs_neg re, Int.natAbs_neg im]

theorem z4_overlap_invariant_mul_neg_i (re im : Int) :
    z4Overlap im (-re) = z4Overlap re im := by
  unfold z4Overlap
  rw [Int.natAbs_neg re]
  omega

/-! ## 6. BF16 -> F_{2^61-1} Exact Scaling & Freivalds {0,1} Miss Witness -/

theorem bf16_scale_2_134_normal_exact (e : Nat) (_he : 1 ≤ e) :
    ((e : Int) - 127) - 7 + 134 = (e : Int) := by
  omega

theorem bf16_scale_2_134_subnormal_pos :
    (-126 : Int) - 7 + 134 = 1 := by
  decide

theorem m61_exact_constant :
    (2 : Nat) ^ 61 - 1 = 2305843009213693951 := by
  decide

theorem freivalds_binary_single_entry_miss (delta : Int) (hdelta : delta ≠ 0) :
    ∃ r : Int, (r = 0 ∨ r = 1) ∧ delta * r = 0 ∧ delta ≠ 0 := by
  exact ⟨0, Or.inl rfl, Int.mul_zero delta, hdelta⟩

theorem int_mul_nonzero_of_nonzero (delta r : Int) (hd : delta ≠ 0) (hr : r ≠ 0) :
    delta * r ≠ 0 := by
  intro h
  rcases Int.mul_eq_zero.mp h with h1 | h2
  · exact hd h1
  · exact hr h2

/-! ## 7. Ghost Operator (2 − U) Prime Escape, Valuation Windows & Quotient Saturation -/

theorem ghost_2_sub_U_odd (n : Nat) (hn : 1 ≤ n) :
    (2 ^ n - 1) % 2 = 1 := by
  cases n with
  | zero => omega
  | succ k =>
    have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
    rw [Nat.pow_succ]
    omega

theorem ghost_2_sub_U_coprime_2 (n : Nat) (hn : 1 ≤ n) :
    Nat.gcd (2 ^ n - 1) 2 = 1 := by
  rw [Nat.gcd_comm, Nat.gcd_rec, ghost_2_sub_U_odd n hn]
  decide

theorem ghost_fermat_factor (m : Nat) :
    2 ^ (2 * m) - 1 = (2 ^ m - 1) * (2 ^ m + 1) := by
  have hpow : 2 ^ (2 * m) = 2 ^ m * 2 ^ m := by
    rw [Nat.two_mul, Nat.pow_add]
  have hpos : 1 ≤ 2 ^ m := Nat.one_le_two_pow
  have hle : 2 ^ m ≤ 2 ^ m * 2 ^ m := Nat.le_mul_of_pos_right (2 ^ m) hpos
  have hexp : (2 ^ m - 1) * (2 ^ m + 1) = 2 ^ m * 2 ^ m - 1 := by
    rw [Nat.mul_add, Nat.sub_mul]
    simp only [Nat.mul_one, Nat.one_mul]
    omega
  rw [hpow, hexp]

theorem odd_diff_two_coprime (a : Nat) (ha : a % 2 = 1) :
    Nat.gcd a (a + 2) = 1 := by
  have h1 : Nat.gcd a (a + 2) = Nat.gcd a 2 := by
    rw [Nat.add_comm a 2, Nat.gcd_add_self_right]
  rw [h1, Nat.gcd_comm, Nat.gcd_rec, ha]
  decide

theorem ghost_fermat_step_coprime (m : Nat) (hm : 1 ≤ m) :
    Nat.gcd (2 ^ m - 1) (2 ^ m + 1) = 1 := by
  have hpos : 1 ≤ 2 ^ m := Nat.one_le_two_pow
  have heq : 2 ^ m + 1 = (2 ^ m - 1) + 2 := by omega
  rw [heq]
  exact odd_diff_two_coprime (2 ^ m - 1) (ghost_2_sub_U_odd m hm)

theorem valuation_window_reject_sound (val ub_exp cut_exp : Int)
    (h1 : val ≤ ub_exp) (h2 : ub_exp < cut_exp) :
    val < cut_exp := by
  omega

theorem quotient_saturation_stop (s0 s1 : Nat)
    (h1 : s0 ≤ s1) (h2 : s1 ≤ s0) :
    s1 = s0 := by
  omega

/-! ## 8. Certified Plato's Key (Procrustes + Adjoint) & Guarded J-56 -/

structure PlatoKeySpace (V : Type) where
  sub : V → V → V
  inner : V → V → Int
  norm : V → Int
  applyR : V → V
  applyRT : V → V
  adjoint_eq : ∀ q k, inner q (applyR k) = inner (applyRT q) k
  ortho_norm : ∀ v, norm (applyR v) = norm v
  applyR_sub : ∀ a b, applyR (sub a b) = sub (applyR a) (applyR b)

theorem plato_adjoint_inner_eq {V : Type} (P : PlatoKeySpace V)
    (s : Int) (q k : V) :
    s * P.inner q (P.applyR k) = s * P.inner (P.applyRT q) k := by
  rw [P.adjoint_eq]

theorem plato_ortho_ball_invariance {V : Type} (P : PlatoKeySpace V)
    (k mu : V) (R : Int)
    (hball : P.norm (P.sub k mu) ≤ R) :
    P.norm (P.sub (P.applyR k) (P.applyR mu)) ≤ R := by
  rw [← P.applyR_sub, P.ortho_norm]
  exact hball

theorem plato_scale_ball_invariance (s d R : Int)
    (hs : 0 ≤ s) (hball : d ≤ R) :
    s * d ≤ s * R :=
  Int.mul_le_mul_of_nonneg_left hball hs

theorem plato_disk_svd_zero_rebuild_admissible {V W : Type}
    (S : LinearOpSpace V W)
    (k mu k_rec mu_rec : V) (smax R : Int) (hs : 0 ≤ smax)
    (hiso : S.normV (S.subV k mu) = S.normV (S.subV k_rec mu_rec))
    (hball_rec : S.normV (S.subV k_rec mu_rec) ≤ R) :
    max 0 (S.normW (S.apply mu) - smax * R) * max 0 (S.normW (S.apply mu) - smax * R) ≤
    S.normW (S.apply k) * S.normW (S.apply k) := by
  have hball_donor : S.normV (S.subV k mu) ≤ R := by
    rw [hiso]
    exact hball_rec
  exact disk_svd_sq_lb S k mu smax R hs hball_donor

def guardedJ56 (conc thr q qProj : Int) : Int :=
  if conc ≥ thr then qProj else q

theorem plato_j56_guard_preserves_clean (conc thr q qProj : Int)
    (hclean : conc < thr) :
    guardedJ56 conc thr q qProj = q := by
  unfold guardedJ56
  have hnot : ¬ (conc ≥ thr) := by omega
  simp [hnot]

theorem plato_j56_orth_proj_kills_trap (qDotU uNormSq : Int)
    (hunit : uNormSq = 1) :
    qDotU - qDotU * uNormSq = 0 := by
  rw [hunit]
  omega

end XenoAlgebraicJewels
