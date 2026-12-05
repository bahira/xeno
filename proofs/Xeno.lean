-- XENO codec primitives, proved in core Lean 4 (no Mathlib).
-- Scope: small arithmetic facts the residual coding (AR modes) relies on.
-- A full formalisation of tANS/BWT/v7/XPv4 is out of scope (multi-month);
-- the C bit tricks are modelled here by their mathematical specification.
--
-- Check: `lean proofs/Xeno.lean` (verified with the elan stable toolchain, exit 0).

namespace Xeno

/-- zigzag maps a signed residual to a Nat so small magnitudes stay small. -/
def zigzag (x : Int) : Nat := if x ≥ 0 then (2 * x).toNat else (-2 * x - 1).toNat

/-- unzigzag is the decoder side. -/
def unzigzag (z : Nat) : Int := if z % 2 = 0 then (z / 2 : Int) else -((z / 2 : Int) + 1)

theorem unzigzag_zigzag (x : Int) : unzigzag (zigzag x) = x := by
  unfold zigzag unzigzag
  split <;> split <;> omega

theorem zigzag_unzigzag (z : Nat) : zigzag (unzigzag z) = z := by
  unfold zigzag unzigzag
  split <;> split <;> omega

theorem zigzag_injective : Function.Injective zigzag := by
  intro a b h
  have := congrArg unzigzag h
  simpa [unzigzag_zigzag] using this

theorem zigzag_surjective : Function.Surjective zigzag := by
  intro z
  exact ⟨unzigzag z, zigzag_unzigzag z⟩

theorem zigzag_bijective : Function.Injective zigzag ∧ Function.Surjective zigzag :=
  ⟨zigzag_injective, zigzag_surjective⟩

theorem zigzag_nonneg (x : Int) (h : x ≥ 0) : zigzag x = (2 * x).toNat := by
  simp [zigzag, h]

theorem zigzag_zero : zigzag 0 = 0 := by decide

theorem unzigzag_zero : unzigzag 0 = 0 := by decide

theorem unzigzag_two_mul (n : Nat) : unzigzag (2 * n) = (n : Int) := by
  unfold unzigzag
  simp

theorem unzigzag_two_mul_succ (n : Nat) : unzigzag (2 * n + 1) = -((n : Int) + 1) := by
  unfold unzigzag
  omega

end Xeno
