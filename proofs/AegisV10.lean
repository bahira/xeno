/-! # XENO-AEGIS-V10 Formal Verification Kernel (Lean 4 core, no Mathlib) -/

namespace XenoAegis

/-! ## 1. Sign-Safe Outward Slack & Active-Mask AABB-L2 Bound -/

theorem sign_safe_outward_slack_int (x delta : Int) (h : 0 ≤ delta) :
    x ≤ x + (Int.natAbs x : Int) * delta := by
  have h1 : (0 : Int) ≤ (Int.natAbs x : Int) := by omega
  have h2 : 0 ≤ (Int.natAbs x : Int) * delta := Int.mul_nonneg h1 h
  omega

theorem neg_naive_slack_unsound : ∃ x eta : Int, 1 ≤ eta ∧ x * eta < x :=
  ⟨-10, 2, by omega, by omega⟩

def aabbGap (q L U : Int) : Int :=
  max 0 (max (L - q) (q - U))

theorem aabbGap_nonneg (q L U : Int) : 0 ≤ aabbGap q L U := by
  unfold aabbGap
  omega

theorem sq_mono_nonneg {a b : Int} (ha : 0 ≤ a) (hab : a ≤ b) : a * a ≤ b * b := by
  have hb : 0 ≤ b := Int.le_trans ha hab
  have h1 : a * a ≤ a * b := Int.mul_le_mul_of_nonneg_left hab ha
  have h2 : a * b ≤ b * b := Int.mul_le_mul_of_nonneg_right hab hb
  exact Int.le_trans h1 h2

theorem sq_neg_eq (a : Int) : (-a) * (-a) = a * a :=
  Int.neg_mul_neg a a

theorem active_mask_aabb_1d_sound (q L U k : Int) (hL : L ≤ k) (hU : k ≤ U) :
    aabbGap q L U * aabbGap q L U ≤ (q - k) * (q - k) := by
  by_cases h1 : q < L
  · have hgap : aabbGap q L U = L - q := by
      unfold aabbGap
      omega
    rw [hgap]
    have hnonneg : 0 ≤ L - q := by omega
    have hle : L - q ≤ k - q := by omega
    have hsq := sq_mono_nonneg hnonneg hle
    have hswap : (k - q) * (k - q) = (q - k) * (q - k) := by
      have : k - q = -(q - k) := by omega
      rw [this]
      exact Int.neg_mul_neg (q - k) (q - k)
    omega
  · by_cases h2 : U < q
    · have hgap : aabbGap q L U = q - U := by
        unfold aabbGap
        omega
      rw [hgap]
      have hnonneg : 0 ≤ q - U := by omega
      have hle : q - U ≤ q - k := by omega
      exact sq_mono_nonneg hnonneg hle
    · have hgap : aabbGap q L U = 0 := by
        unfold aabbGap
        omega
      rw [hgap]
      rcases Int.le_total 0 (q - k) with h | h
      · simpa using Int.mul_nonneg h h
      · have hneg : 0 ≤ -(q - k) := by omega
        have hsq : (-(q - k)) * (-(q - k)) = (q - k) * (q - k) := Int.neg_mul_neg (q - k) (q - k)
        rw [← hsq]
        exact Int.mul_nonneg hneg hneg

def sumList (S : List Nat) (f : Nat → Int) : Int :=
  match S with
  | [] => 0
  | d :: ds => f d + sumList ds f

theorem active_mask_aabb_sum_sound
    (S : List Nat) (q L U k : Nat → Int)
    (hBox : ∀ d, L d ≤ k d ∧ k d ≤ U d) :
    sumList S (fun d => aabbGap (q d) (L d) (U d) * aabbGap (q d) (L d) (U d)) ≤
    sumList S (fun d => (q d - k d) * (q d - k d)) := by
  induction S with
  | nil => simp [sumList]
  | cons d ds ih =>
    simp only [sumList]
    have hd := active_mask_aabb_1d_sound (q d) (L d) (U d) (k d) (hBox d).1 (hBox d).2
    exact Int.add_le_add hd ih

/-! ## 2. Certified Moving-Obstacle & Quadratic-Interference Bounds -/

structure EuclideanKernel (V : Type) where
  sub : V → V → V
  norm : V → Int
  inner : V → V → Int
  norm_nonneg : ∀ x, 0 ≤ norm x
  triangle_sub : ∀ a b c, norm (sub a c) ≤ norm (sub a b) + norm (sub b c)
  sub_antisymm_norm : ∀ a b, norm (sub a b) = norm (sub b a)
  cauchy_schwarz_abs : ∀ u v, Int.natAbs (inner u v) ≤ Int.natAbs (norm u * norm v)
  inner_sub_split : ∀ q k mu, inner q mu = inner q k + inner q (sub mu k)

theorem moving_obstacle_upper_bound {V : Type} (E : EuclideanKernel V)
    (k mu x_obs : V) (R : Int) (hBall : E.norm (E.sub k mu) ≤ R) :
    E.norm (E.sub k x_obs) ≤ E.norm (E.sub mu x_obs) + R := by
  have htri := E.triangle_sub k mu x_obs
  omega

theorem hard_collision_prune_sound {V : Type} (E : EuclideanKernel V)
    (k mu x_obs : V) (R r_safe : Int)
    (hBall : E.norm (E.sub k mu) ≤ R)
    (hPrune : E.norm (E.sub mu x_obs) + R < r_safe) :
    E.norm (E.sub k x_obs) < r_safe := by
  have hub := moving_obstacle_upper_bound E k mu x_obs R hBall
  omega

theorem reverse_triangle_lower_bound {V : Type} (E : EuclideanKernel V)
    (q k mu : V) (R : Int) (hBall : E.norm (E.sub k mu) ≤ R) :
    E.norm (E.sub q mu) - R ≤ E.norm (E.sub q k) := by
  have htri := E.triangle_sub q k mu
  have hsym : E.norm (E.sub k mu) = E.norm (E.sub mu k) := E.sub_antisymm_norm k mu
  omega

theorem quadratic_nulling_lower_bound {V : Type} (E : EuclideanKernel V)
    (q k mu : V) (R : Int)
    (_hR : 0 ≤ R)
    (hBall : E.norm (E.sub k mu) ≤ R) :
    (Int.natAbs (E.inner q mu) : Int) - E.norm q * R ≤ (Int.natAbs (E.inner q k) : Int) := by
  have hsplit := E.inner_sub_split q k mu
  have hcs := E.cauchy_schwarz_abs q (E.sub mu k)
  have hq0 : 0 ≤ E.norm q := E.norm_nonneg q
  have hmk0 : 0 ≤ E.norm (E.sub mu k) := E.norm_nonneg (E.sub mu k)
  have hsym : E.norm (E.sub mu k) = E.norm (E.sub k mu) := E.sub_antisymm_norm mu k
  have hmkR : E.norm (E.sub mu k) ≤ R := by omega
  have hmul : E.norm q * E.norm (E.sub mu k) ≤ E.norm q * R :=
    Int.mul_le_mul_of_nonneg_left hmkR hq0
  have hprod0 : 0 ≤ E.norm q * E.norm (E.sub mu k) := Int.mul_nonneg hq0 hmk0
  have habs_prod : (Int.natAbs (E.norm q * E.norm (E.sub mu k)) : Int) =
      E.norm q * E.norm (E.sub mu k) := by omega
  have htri_abs : (Int.natAbs (E.inner q mu) : Int) ≤
      (Int.natAbs (E.inner q k) : Int) + (Int.natAbs (E.inner q (E.sub mu k)) : Int) := by
    rw [hsplit]
    omega
  omega

/-! ## 3. Bit-Exact 1T == 8T Associativity & Mersenne 2^61-1 Reduction -/

theorem int_foldl_app (xs ys : List Int) (init : Int) :
    (xs ++ ys).foldl (· + ·) init = ys.foldl (· + ·) (xs.foldl (· + ·) init) :=
  List.foldl_append

theorem int_foldl_init_shift (xs : List Int) (a b : Int) :
    xs.foldl (· + ·) (a + b) = a + xs.foldl (· + ·) b := by
  induction xs generalizing a b with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons]
    have hassoc : a + b + x = a + (b + x) := Int.add_assoc a b x
    rw [hassoc]
    exact ih a (b + x)

theorem bf16_associative_bucket_invariance (xs : List Int) :
    xs.foldl (· + ·) 0 = xs.foldr (· + ·) 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.foldl_cons, List.foldr_cons, Int.zero_add]
    rw [← ih]
    simpa using int_foldl_init_shift rest x 0

def M61 : Nat := 2^61 - 1

theorem mersenne61_reduction_exact (hi lo : Nat) :
    (hi * 2^61 + lo) % M61 = (hi + lo) % M61 := by
  have hM : 2^61 = M61 + 1 := by decide
  rw [hM, Nat.mul_add, Nat.mul_one, Nat.add_assoc, Nat.add_comm, Nat.add_mul_mod_self_right]

/-! ## 4. Exact 48-Bit rANS Reciprocal Division Invariant -/

theorem rans_reciprocal_div_exact (F x : Nat) (hF : 0 < F)
    (hBound : x * ((((2^48 + F - 1) / F) * F) - 2^48) < 2^48) :
    (x * ((2^48 + F - 1) / F)) / 2^48 = x / F := by
  generalize hS : 2^48 = S at *
  generalize hM : (S + F - 1) / F = M at *
  have hS_pos : 0 < S := by omega
  have hMF_ge : S ≤ M * F := by
    have h := Nat.div_add_mod (S + F - 1) F
    rw [hM] at h
    rw [Nat.mul_comm F M] at h   -- omega does not know commutativity
    have hmod := Nat.mod_lt (S + F - 1) hF
    omega
  have hr : M * F = S + (M * F - S) := (Nat.add_sub_of_le hMF_ge).symm
  have hBound' : x * (M * F - S) < S := hBound
  show (x * M) / S = x / F
  generalize hq : x / F = q at *
  generalize hrem : x % F = rem at *
  have hx_eq : x = q * F + rem := by
    have := Nat.div_add_mod x F
    rw [hq, hrem] at this
    rw [Nat.mul_comm q F]   -- omega does not know commutativity
    omega
  have hrem_lt : rem < F := by
    rw [← hrem]; exact Nat.mod_lt x hF
  have hlo : q * S ≤ x * M := by
    calc q * S ≤ q * (S + (M * F - S)) := Nat.mul_le_mul_left q (Nat.le_add_right S (M * F - S))
      _ = q * (M * F) := by rw [← hr]
      _ = (q * F) * M := by rw [Nat.mul_assoc, Nat.mul_comm F M, ← Nat.mul_assoc]
      _ ≤ (q * F + rem) * M := Nat.mul_le_mul_right M (Nat.le_add_right (q * F) rem)
      _ = x * M := by rw [← hx_eq]
  have hF_xm : F * (x * M) = F * (q * S) + (rem * S + x * (M * F - S)) := by
    calc F * (x * M) = x * (M * F) := by rw [Nat.mul_comm F (x * M), Nat.mul_assoc]
      _ = x * (S + (M * F - S)) := congrArg (fun t => x * t) hr
      _ = x * S + x * (M * F - S) := Nat.mul_add x S (M * F - S)
      _ = (q * F + rem) * S + x * (M * F - S) := by rw [hx_eq]
      _ = q * F * S + rem * S + x * (M * F - S) := by rw [Nat.add_mul]
      _ = F * (q * S) + (rem * S + x * (M * F - S)) := by
        have hk : q * F * S = F * (q * S) := by
          rw [Nat.mul_assoc, Nat.mul_comm F S, ← Nat.mul_assoc, Nat.mul_comm]
        rw [hk, Nat.add_assoc]
  have hrem_le : rem ≤ F - 1 := by omega
  have hremS_le : rem * S ≤ (F - 1) * S := Nat.mul_le_mul_right S hrem_le
  have hFS : (F - 1) * S + S = F * S := by
    cases F with
    | zero => exact absurd hF (Nat.lt_irrefl 0)
    | succ f' => simp [Nat.succ_mul]
  have hr_sum_lt : rem * S + x * (M * F - S) < F * S := by omega
  have h_q1S : (q + 1) * S = q * S + S := by rw [Nat.add_mul, Nat.one_mul]
  have h_rhs : F * ((q + 1) * S) = F * (q * S) + F * S := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_add]
  have hF_hi : F * (x * M) < F * ((q + 1) * S) := by
    rw [hF_xm, h_rhs]
    exact Nat.add_lt_add_left hr_sum_lt (F * (q * S))
  have hhi : x * M < (q + 1) * S :=
    (Nat.mul_lt_mul_left hF).mp hF_hi
  have hrem_xM : x * M - q * S < S := by omega
  have h_decomp : x * M = S * q + (x * M - q * S) := by
    rw [Nat.mul_comm S q]; omega
  rw [h_decomp, Nat.mul_add_div hS_pos, Nat.div_eq_of_lt hrem_xM, Nat.add_zero]

end XenoAegis
