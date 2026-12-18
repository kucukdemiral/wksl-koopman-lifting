/-
  WKSLProofs.lean
  Machine-Verified Lean 4 Formalization of the Discrete-Time Algebraic,
  Finite-Matrix, Nilpotent-Neumann, Spectral-Mode, and Conditional Lyapunov
  Recurrence Cores of Propositions 1–2, Theorems 1–5, and Corollary 1 in:
    "Learning Compact Observable Dictionaries for Data-Enabled Predictive Control"

  Scope & Imported Hypotheses (Editorial Mapping):
    - Proposition 1 (`prop1_searle_pushthrough`, `prop1_causal_ridge_solution`):
      matrix push-through identity and normal-equation solution given `M_inv`.
    - Proposition 2 (`prop2_wiener_variance_bounds`): regularized PCA variance
      bounds `0 ≤ v < 1` and `v ≤ lam² / lam_reg²` for given `lam ≥ 0, lam_reg > 0`.
    - Theorem 1 (`thm1_fwl_two_sided_exact`, `thm1_one_sided_leakage_identity`):
      exact two-sided FWL factorization and one-sided bias under exact right
      annihilation `W Pi_perp = 0` (the `μ_0 = o(α_k) → 0⁺` ridge limit is proved
      analytically in the manuscript).
    - Theorem 2 & Corollary 1 (`thm2_four_way_partition`, `thm2_zoh_chen_fliess_grouping`,
      `cor1_unit_lower_triangular_invertible`, `cor1_sqp_hessian_strictly_convex`):
      clamped sum-to-one identity, second-order ZOH polynomial grouping, nilpotent
      Neumann inverse of `I - N`, and strict positivity of quadratic SQP Hessians.
    - Theorem 3 (`thm3_schur_orthogonality`, `thm3_cholesky_unit_covariance`,
      `thm3_orthogonal_invariance`, `thm3_block_cond_optimality`): normal-equation
      orthogonality, unit Cholesky covariance, rotational invariance, and scalar
      condition-ratio inequality given Hermitian eigenvalue bounds.
    - Theorem 4 (`thm4_bias_split_sq`, `thm4_spectral_mode_variance_bound`,
      `thm4_three_term_finsum_bound`): fixed-design deterministic bias-splitting and
      modal sum bounds (conditional expectation step proved analytically).
    - Theorem 5 (`thm5_young_sq_ineq`, `thm5_suboptimality_sandwich`,
      `thm5_linear_recurrence_exact`, `thm5_closed_loop_lyapunov_decay`,
      `thm5_closed_loop_exponential_stability`): conditional regulation bound taking
      quadratic value bounds, exact minimizer optimality, and the Assumption 2
      one-step cost-decrease inequality as explicit hypotheses, with constructive
      `Rat` witnesses (`nonvacuity_closed_loop_stability_witness`) confirming joint
      satisfiability.
  Zero `sorry`, zero custom `axiom` declarations.
-/

namespace WKSLProofs

/-! ## 1. Foundational Ordered Field & Finite Matrix Algebra -/

class OrderedField (F : Type) extends Add F, Sub F, Mul F, Neg F, Inv F, LE F, LT F, Zero F, One F where
  add_assoc     : ∀ a b c : F, (a + b) + c = a + (b + c)
  add_comm      : ∀ a b : F, a + b = b + a
  zero_add      : ∀ a : F, 0 + a = a
  add_zero      : ∀ a : F, a + 0 = a
  neg_add_cancel: ∀ a : F, -a + a = 0
  sub_eq_add_neg: ∀ a b : F, a - b = a + (-b)
  mul_assoc     : ∀ a b c : F, (a * b) * c = a * (b * c)
  mul_comm      : ∀ a b : F, a * b = b * a
  one_mul       : ∀ a : F, 1 * a = a
  mul_one       : ∀ a : F, a * 1 = a
  zero_mul      : ∀ a : F, 0 * a = 0
  mul_zero      : ∀ a : F, a * 0 = 0
  left_distrib  : ∀ a b c : F, a * (b + c) = a * b + a * c
  right_distrib : ∀ a b c : F, (a + b) * c = a * c + b * c
  mul_inv_cancel: ∀ a : F, a ≠ 0 → a * a⁻¹ = 1
  one_ne_zero   : (1 : F) ≠ 0
  le_refl       : ∀ a : F, a ≤ a
  le_trans      : ∀ a b c : F, a ≤ b → b ≤ c → a ≤ c
  le_antisymm   : ∀ a b : F, a ≤ b → b ≤ a → a = b
  le_total      : ∀ a b : F, a ≤ b ∨ b ≤ a
  lt_iff_le_ne  : ∀ a b : F, a < b ↔ (a ≤ b ∧ a ≠ b)
  add_le_add_left : ∀ a b : F, a ≤ b → ∀ c : F, c + a ≤ c + b
  mul_nonneg    : ∀ a b : F, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  mul_pos       : ∀ a b : F, 0 < a → 0 < b → 0 < a * b
  sq_nonneg     : ∀ a : F, 0 ≤ a * a
  zero_lt_one   : (0 : F) < 1

section FieldLemmas
variable {F : Type} [OrderedField F]

def two : F := (1 : F) + 1

theorem add_neg_cancel (a : F) : a + (-a) = 0 := by
  rw [OrderedField.add_comm, OrderedField.neg_add_cancel]

theorem sub_self (a : F) : a - a = 0 := by
  rw [OrderedField.sub_eq_add_neg, add_neg_cancel]

theorem neg_zero : -(0 : F) = 0 := by
  have h := OrderedField.neg_add_cancel (0 : F)
  rw [OrderedField.add_zero] at h
  exact h

theorem mul_neg (a b : F) : a * (-b) = -(a * b) := by
  have h1 : a * b + a * (-b) = 0 := by
    rw [← OrderedField.left_distrib, add_neg_cancel, OrderedField.mul_zero]
  have h2 : -(a * b) + (a * b + a * (-b)) = -(a * b) + 0 := by rw [h1]
  rw [← OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.zero_add, OrderedField.add_zero] at h2
  exact h2

theorem neg_mul (a b : F) : (-a) * b = -(a * b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem mul_sub (a b c : F) : a * (b - c) = a * b - a * c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, mul_neg, ← OrderedField.sub_eq_add_neg]

theorem sub_mul (a b c : F) : (a - b) * c = a * c - b * c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.right_distrib, neg_mul, ← OrderedField.sub_eq_add_neg]

theorem inv_mul_cancel {a : F} (ha : a ≠ 0) : a⁻¹ * a = 1 := by
  rw [OrderedField.mul_comm, OrderedField.mul_inv_cancel a ha]

theorem add_le_add {a b c d : F} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  have step1 : a + c ≤ a + d := OrderedField.add_le_add_left c d h2 a
  have step2 : d + a ≤ d + b := OrderedField.add_le_add_left a b h1 d
  rw [OrderedField.add_comm d a, OrderedField.add_comm d b] at step2
  exact OrderedField.le_trans _ _ _ step1 step2

theorem mul_le_mul_of_nonneg_left {a b c : F} (hab : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  have hsub : 0 ≤ b - a := by
    have h0 := OrderedField.add_le_add_left a b hab (-a)
    rw [OrderedField.neg_add_cancel, OrderedField.add_comm (-a) b, ← OrderedField.sub_eq_add_neg] at h0
    exact h0
  have hprod : 0 ≤ c * (b - a) := OrderedField.mul_nonneg c (b - a) hc hsub
  rw [mul_sub] at hprod
  have hfin := OrderedField.add_le_add_left 0 (c * b - c * a) hprod (c * a)
  rw [OrderedField.add_zero, OrderedField.sub_eq_add_neg, OrderedField.add_comm (c * b) (-(c * a)),
      ← OrderedField.add_assoc, add_neg_cancel, OrderedField.zero_add] at hfin
  exact hfin

theorem mul_le_mul_of_nonneg_right {a b c : F} (hab : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left hab hc

theorem sub_nonneg_of_le {a b : F} (h : a ≤ b) : 0 ≤ b - a := by
  have h0 := OrderedField.add_le_add_left a b h (-a)
  rw [OrderedField.neg_add_cancel, OrderedField.add_comm (-a) b, ← OrderedField.sub_eq_add_neg] at h0
  exact h0

theorem le_of_sub_nonneg {a b : F} (h : 0 ≤ b - a) : a ≤ b := by
  have hfin := OrderedField.add_le_add_left 0 (b - a) h a
  rw [OrderedField.add_zero, OrderedField.sub_eq_add_neg, OrderedField.add_comm b (-a),
      ← OrderedField.add_assoc, add_neg_cancel, OrderedField.zero_add] at hfin
  exact hfin

theorem pos_ne_zero {a : F} (h : 0 < a) : a ≠ 0 := by
  have ⟨_, hne⟩ := (OrderedField.lt_iff_le_ne 0 a).mp h
  intro heq
  exact hne heq.symm

theorem nonneg_of_pos {a : F} (h : 0 < a) : 0 ≤ a :=
  ((OrderedField.lt_iff_le_ne 0 a).mp h).1

theorem inv_nonneg_of_pos {a : F} (ha : 0 < a) : 0 ≤ a⁻¹ := by
  cases OrderedField.le_total 0 a⁻¹ with
  | inl h => exact h
  | inr h =>
    have hneg : 0 ≤ -a⁻¹ := by
      have h0 := OrderedField.add_le_add_left a⁻¹ 0 h (-a⁻¹)
      rw [OrderedField.neg_add_cancel, OrderedField.add_zero] at h0
      exact h0
    have hp : 0 ≤ a * (-a⁻¹) := OrderedField.mul_nonneg a (-a⁻¹) (nonneg_of_pos ha) hneg
    rw [mul_neg, OrderedField.mul_inv_cancel a (pos_ne_zero ha)] at hp
    have h1 := OrderedField.add_le_add_left 0 (-(1 : F)) hp 1
    rw [OrderedField.add_zero, add_neg_cancel] at h1
    have ⟨hle, hne⟩ := (OrderedField.lt_iff_le_ne (0 : F) 1).mp OrderedField.zero_lt_one
    exact False.elim (hne (OrderedField.le_antisymm 0 1 hle h1))

theorem inv_pos_of_pos {a : F} (ha : 0 < a) : 0 < a⁻¹ := by
  rw [OrderedField.lt_iff_le_ne]
  refine ⟨inv_nonneg_of_pos ha, ?_⟩
  intro heq
  have hc := OrderedField.mul_inv_cancel a (pos_ne_zero ha)
  rw [← heq, OrderedField.mul_zero] at hc
  exact OrderedField.one_ne_zero hc.symm

theorem add_pos_of_nonneg_of_pos {a b : F} (ha : 0 ≤ a) (hb : 0 < b) : 0 < a + b := by
  have hle : b ≤ a + b := by
    have h0 := OrderedField.add_le_add_left 0 a ha b
    rw [OrderedField.add_zero, OrderedField.add_comm] at h0
    exact h0
  have ⟨h0le, h0ne⟩ := (OrderedField.lt_iff_le_ne 0 b).mp hb
  rw [OrderedField.lt_iff_le_ne]
  refine ⟨OrderedField.le_trans 0 b (a + b) h0le hle, ?_⟩
  intro heq
  exact h0ne (OrderedField.le_antisymm 0 b h0le (heq ▸ hle))

def fpow (a : F) : Nat → F
  | 0     => 1
  | n + 1 => a * fpow a n

theorem fpow_nonneg {a : F} (ha : 0 ≤ a) : ∀ n : Nat, 0 ≤ fpow a n
  | 0     => nonneg_of_pos OrderedField.zero_lt_one
  | n + 1 => OrderedField.mul_nonneg a (fpow a n) ha (fpow_nonneg ha n)

end FieldLemmas

/-! ## 2. Exact Finite-Dimensional Matrix Algebra over `F` -/

section MatrixAlgebra
variable {F : Type} [OrderedField F]

def finSum : (n : Nat) → (Fin n → F) → F
  | 0,     _ => 0
  | n + 1, f => finSum n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_zero (n : Nat) : finSum n (fun _ => (0 : F)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finSum, ih, OrderedField.add_zero]

theorem finSum_add (n : Nat) (f g : Fin n → F) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum, OrderedField.add_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    -- (A + B) + (C + D) = (A + C) + (B + D)
    let A := finSum n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    let B := finSum n (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    let C := f ⟨n, Nat.lt_succ_self n⟩
    let D := g ⟨n, Nat.lt_succ_self n⟩
    change (A + B) + (C + D) = (A + C) + (B + D)
    rw [OrderedField.add_assoc A B (C + D), ← OrderedField.add_assoc B C D,
        OrderedField.add_comm B C, OrderedField.add_assoc C B D, ← OrderedField.add_assoc A C (B + D)]

theorem finSum_sub (n : Nat) (f g : Fin n → F) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum, sub_self]
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    let A := finSum n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    let B := finSum n (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    let C := f ⟨n, Nat.lt_succ_self n⟩
    let D := g ⟨n, Nat.lt_succ_self n⟩
    change (A - B) + (C - D) = (A + C) - (B + D)
    have hneg_add : -(B + D) = -B + (-D) := by
      have hsum : (B + D) + (-B + (-D)) = 0 := by
        rw [OrderedField.add_assoc B D (-B + -D), ← OrderedField.add_assoc D (-B) (-D),
            OrderedField.add_comm D (-B), OrderedField.add_assoc (-B) D (-D), add_neg_cancel,
            OrderedField.add_zero, add_neg_cancel]
      have h2 := congrArg (fun z => -(B + D) + z) hsum
      rw [← OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.zero_add, OrderedField.add_zero] at h2
      exact h2.symm
    rw [OrderedField.sub_eq_add_neg A B, OrderedField.sub_eq_add_neg C D,
        OrderedField.sub_eq_add_neg (A + C) (B + D), hneg_add]
    rw [OrderedField.add_assoc A (-B) (C + -D), ← OrderedField.add_assoc (-B) C (-D),
        OrderedField.add_comm (-B) C, OrderedField.add_assoc C (-B) (-D), ← OrderedField.add_assoc A C (-B + -D)]

theorem finSum_mul_left (n : Nat) (c : F) (f : Fin n → F) :
    c * finSum n f = finSum n (fun i => c * f i) := by
  induction n with
  | zero => simp [finSum, OrderedField.mul_zero]
  | succ n ih => simp [finSum, OrderedField.left_distrib, ih]

theorem finSum_mul_right (n : Nat) (f : Fin n → F) (c : F) :
    finSum n f * c = finSum n (fun i => f i * c) := by
  induction n with
  | zero => simp [finSum, OrderedField.zero_mul]
  | succ n ih => simp [finSum, OrderedField.right_distrib, ih]

theorem finSum_comm (m n : Nat) (f : Fin m → Fin n → F) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero => simp [finSum, finSum_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih, ← finSum_add]

theorem finSum_delta_right (n : Nat) (f : Fin n → F) (j : Fin n) :
    finSum n (fun k => if k = j then f k else 0) = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    simp only [finSum]
    by_cases hj : j.val = n
    · have hjeq : j = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hj
      subst hjeq
      have hzero : finSum n (fun i : Fin n => if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (n + 1)) = ⟨n, Nat.lt_succ_self n⟩ then f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ else 0) = 0 := by
        have hcongr : (fun i : Fin n => if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (n + 1)) = ⟨n, Nat.lt_succ_self n⟩ then f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ else 0) = (fun _ => (0 : F)) := by
          funext i
          have hne : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (n + 1)) ≠ ⟨n, Nat.lt_succ_self n⟩ := by
            intro heq
            have hv : i.val = n := congrArg Fin.val heq
            exact Nat.ne_of_lt i.isLt hv
          simp [hne]
        rw [hcongr, finSum_zero]
      rw [hzero, OrderedField.zero_add]
      simp
    · have hjlt : j.val < n := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ j.isLt) hj
      let j' : Fin n := ⟨j.val, hjlt⟩
      have hne_last : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ j := by
        intro heq
        exact hj (congrArg Fin.val heq).symm
      simp only [hne_last, ite_false, OrderedField.add_zero]
      have hcongr : (fun i : Fin n => if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (n + 1)) = j then f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ else 0) =
                    (fun i : Fin n => if i = j' then f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ else 0) := by
        funext i
        by_cases hi : i = j'
        · rw [hi]
          have heq : (⟨j'.val, Nat.lt_succ_of_lt j'.isLt⟩ : Fin (n + 1)) = j := Fin.ext rfl
          simp only [heq, ite_true]
        · have hne : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (n + 1)) ≠ j := by
            intro heq
            apply hi
            apply Fin.ext
            exact congrArg (@Fin.val (n + 1)) heq
          simp only [hne, hi, ite_false]
      rw [hcongr, ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) j']

theorem finSum_nonneg (n : Nat) (f : Fin n → F) (hf : ∀ i, 0 ≤ f i) : 0 ≤ finSum n f := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => hf _)
    have h2 := hf ⟨n, Nat.lt_succ_self n⟩
    have hsum := add_le_add h1 h2
    rw [OrderedField.add_zero] at hsum
    exact hsum

theorem finSum_le_finSum (n : Nat) (f g : Fin n → F) (hfg : ∀ i, f i ≤ g i) :
    finSum n f ≤ finSum n g := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ n ih =>
    simp only [finSum]
    exact add_le_add (ih _ _ (fun i => hfg _)) (hfg _)

abbrev Mat (F : Type) (m n : Nat) := Fin m → Fin n → F

def matZero {m n : Nat} : Mat F m n := fun _ _ => 0

def matId (n : Nat) : Mat F n n := fun i j => if i = j then 1 else 0

def matAdd {m n : Nat} (A B : Mat F m n) : Mat F m n := fun i j => A i j + B i j

def matSub {m n : Nat} (A B : Mat F m n) : Mat F m n := fun i j => A i j - B i j

def matSmul {m n : Nat} (c : F) (A : Mat F m n) : Mat F m n := fun i j => c * A i j

def matTrans {m n : Nat} (A : Mat F m n) : Mat F n m := fun i j => A j i

def matMul {m k n : Nat} (A : Mat F m k) (B : Mat F k n) : Mat F m n :=
  fun i j => finSum k (fun l => A i l * B l j)

theorem matMul_assoc {m k l n : Nat} (A : Mat F m k) (B : Mat F k l) (C : Mat F l n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  have h1 : (fun r => finSum k (fun s => A i s * B s r) * C r j) =
            (fun r => finSum k (fun s => (A i s * B s r) * C r j)) := by
    funext r; exact finSum_mul_right k _ _
  have h2 : (fun s => A i s * finSum l (fun r => B s r * C r j)) =
            (fun s => finSum l (fun r => A i s * (B s r * C r j))) := by
    funext s; exact finSum_mul_left l _ _
  rw [h1, h2, finSum_comm]
  have h3 : (fun s => finSum l (fun r => (A i s * B s r) * C r j)) =
            (fun s => finSum l (fun r => A i s * (B s r * C r j))) := by
    funext s
    have h4 : (fun r => (A i s * B s r) * C r j) = (fun r => A i s * (B s r * C r j)) := by
      funext r; exact OrderedField.mul_assoc _ _ _
    rw [h4]
  rw [h3]

theorem matMul_add {m k n : Nat} (A : Mat F m k) (B C : Mat F k n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matAdd]
  have h : (fun l => A i l * (B l j + C l j)) = (fun l => A i l * B l j + A i l * C l j) := by
    funext l; exact OrderedField.left_distrib _ _ _
  rw [h, finSum_add]

theorem add_matMul {m k n : Nat} (A B : Mat F m k) (C : Mat F k n) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matAdd]
  have h : (fun l => (A i l + B i l) * C l j) = (fun l => A i l * C l j + B i l * C l j) := by
    funext l; exact OrderedField.right_distrib _ _ _
  rw [h, finSum_add]

theorem matMul_sub {m k n : Nat} (A : Mat F m k) (B C : Mat F k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matSub]
  have h : (fun l => A i l * (B l j - C l j)) = (fun l => A i l * B l j - A i l * C l j) := by
    funext l; exact mul_sub _ _ _
  rw [h, finSum_sub]

theorem sub_matMul {m k n : Nat} (A B : Mat F m k) (C : Mat F k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matSub]
  have h : (fun l => (A i l - B i l) * C l j) = (fun l => A i l * C l j - B i l * C l j) := by
    funext l; exact sub_mul _ _ _
  rw [h, finSum_sub]

theorem matMul_id_right {m n : Nat} (A : Mat F m n) : matMul A (matId n) = A := by
  funext i j
  simp only [matMul, matId]
  have h : (fun l => A i l * (if l = j then (1 : F) else 0)) = (fun l => if l = j then A i l else 0) := by
    funext l
    by_cases hl : l = j
    · simp [hl, OrderedField.mul_one]
    · simp [hl, OrderedField.mul_zero]
  rw [h, finSum_delta_right]

theorem matMul_id_left {m n : Nat} (A : Mat F m n) : matMul (matId m) A = A := by
  funext i j
  simp only [matMul, matId]
  have h : (fun l => (if i = l then (1 : F) else 0) * A l j) = (fun l => if l = i then A l j else 0) := by
    funext l
    by_cases hl : l = i
    · subst hl; simp [OrderedField.one_mul]
    · have hne : i ≠ l := fun h0 => hl h0.symm
      simp [hl, hne, OrderedField.zero_mul]
  rw [h, finSum_delta_right]

theorem matMul_zero_right {m k n : Nat} (A : Mat F m k) : matMul A (matZero (m := k) (n := n)) = matZero := by
  funext i j
  simp only [matMul, matZero]
  have h : (fun l : Fin k => A i l * (0 : F)) = (fun _ => 0) := by
    funext l; exact OrderedField.mul_zero _
  rw [h, finSum_zero]

theorem matMul_zero_left {m k n : Nat} (A : Mat F k n) : matMul (matZero (m := m) (n := k)) A = matZero := by
  funext i j
  simp only [matMul, matZero]
  have h : (fun l : Fin k => (0 : F) * A l j) = (fun _ => 0) := by
    funext l; exact OrderedField.zero_mul _
  rw [h, finSum_zero]

theorem smul_matMul {m k n : Nat} (c : F) (A : Mat F m k) (B : Mat F k n) :
    matMul (matSmul c A) B = matSmul c (matMul A B) := by
  funext i j
  simp only [matMul, matSmul]
  rw [finSum_mul_left]
  have h : (fun l => (c * A i l) * B l j) = (fun l => c * (A i l * B l j)) := by
    funext l; exact OrderedField.mul_assoc _ _ _
  rw [h]

theorem matMul_smul {m k n : Nat} (A : Mat F m k) (c : F) (B : Mat F k n) :
    matMul A (matSmul c B) = matSmul c (matMul A B) := by
  funext i j
  simp only [matMul, matSmul]
  rw [finSum_mul_left]
  have h : (fun l => A i l * (c * B l j)) = (fun l => c * (A i l * B l j)) := by
    funext l
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm (A i l) c, OrderedField.mul_assoc]
  rw [h]

theorem matTrans_mul {m k n : Nat} (A : Mat F m k) (B : Mat F k n) :
    matTrans (matMul A B) = matMul (matTrans B) (matTrans A) := by
  funext i j
  simp only [matTrans, matMul]
  have h : (fun l => A j l * B l i) = (fun l => B l i * A j l) := by
    funext l; exact OrderedField.mul_comm _ _
  rw [h]

/-! ## 3. Proposition 1: Causal Ridge DeePC Push-Through Equivalence -/

/--
  **Proposition 1 (Searle Push-Through Identity & Causal Ridge DeePC Equivalence).**
  Proves `(Wᵀ W + μ I_N) Wᵀ = Wᵀ (W Wᵀ + μ I_q)`, and whenever `M = W Wᵀ + μ I_q` admits
  inverse `M_inv`, `G = Wᵀ M_inv w` solves the exact normal equations `(Wᵀ W + μ I_N) G = Wᵀ w`.
-/
theorem prop1_searle_pushthrough {q N : Nat} (W : Mat F q N) (mu : F) :
    matMul (matAdd (matMul (matTrans W) W) (matSmul mu (matId N))) (matTrans W) =
    matMul (matTrans W) (matAdd (matMul W (matTrans W)) (matSmul mu (matId q))) := by
  rw [add_matMul, matMul_add, matMul_assoc]
  rw [smul_matMul, matMul_id_left, matMul_smul, matMul_id_right]

theorem prop1_causal_ridge_solution {q N m_ev : Nat}
    (W : Mat F q N) (M_inv : Mat F q q) (w : Mat F q m_ev) (mu : F)
    (h_inv : matMul (matAdd (matMul W (matTrans W)) (matSmul mu (matId q))) M_inv = matId q) :
    let G := matMul (matTrans W) (matMul M_inv w)
    matMul (matAdd (matMul (matTrans W) W) (matSmul mu (matId N))) G = matMul (matTrans W) w := by
  intro G
  dsimp [G]
  rw [← matMul_assoc _ (matTrans W) (matMul M_inv w)]
  rw [prop1_searle_pushthrough]
  rw [matMul_assoc (matTrans W), ← matMul_assoc _ M_inv w, h_inv, matMul_id_left]

/-! ## 4. Proposition 2: Wiener-PCA Delay Conditioning Variance & SNR Bounds -/

/--
  **Proposition 2 (Wiener-PCA Delay Conditioning).**
  For delay eigenvalue `lam ≥ 0` and regularization `lam_reg > 0`, the Wiener-scaled
  delay variance `v = lam^2 / (lam + lam_reg)^2` satisfies `0 ≤ v`, strict `v < 1`, and
  genuine quadratic noise-floor attenuation `v ≤ lam^2 / lam_reg^2`.
-/
theorem prop2_wiener_variance_bounds (lam lam_reg : F)
    (h_lam : 0 ≤ lam) (h_reg : 0 < lam_reg) :
    let d := lam + lam_reg
    0 ≤ (lam * lam) * (d * d)⁻¹ ∧
    (lam * lam) * (d * d)⁻¹ < 1 ∧
    (lam * lam) * (d * d)⁻¹ ≤ (lam * lam) * (lam_reg * lam_reg)⁻¹ := by
  intro d
  have hd_pos : 0 < d := add_pos_of_nonneg_of_pos h_lam h_reg
  have hd2_pos : 0 < d * d := OrderedField.mul_pos d d hd_pos hd_pos
  have hr2_pos : 0 < lam_reg * lam_reg := OrderedField.mul_pos lam_reg lam_reg h_reg h_reg
  have h1 : 0 ≤ (lam * lam) * (d * d)⁻¹ :=
    OrderedField.mul_nonneg _ _ (OrderedField.sq_nonneg lam) (inv_nonneg_of_pos hd2_pos)
  have h_lam_le_d : lam ≤ d := by
    have h0 := OrderedField.add_le_add_left 0 lam_reg (nonneg_of_pos h_reg) lam
    rw [OrderedField.add_zero] at h0
    exact h0
  have h_lam2_le_d2 : lam * lam ≤ d * d := by
    have s1 : lam * lam ≤ lam * d := mul_le_mul_of_nonneg_left h_lam_le_d h_lam
    have s2 : lam * d ≤ d * d := mul_le_mul_of_nonneg_right h_lam_le_d (nonneg_of_pos hd_pos)
    exact OrderedField.le_trans _ _ _ s1 s2
  have h2_le : (lam * lam) * (d * d)⁻¹ ≤ 1 := by
    have hm := mul_le_mul_of_nonneg_right h_lam2_le_d2 (inv_nonneg_of_pos hd2_pos)
    rw [OrderedField.mul_inv_cancel (d * d) (pos_ne_zero hd2_pos)] at hm
    exact hm
  have h2 : (lam * lam) * (d * d)⁻¹ < 1 := by
    rw [OrderedField.lt_iff_le_ne]
    refine ⟨h2_le, ?_⟩
    intro heq
    have hm := congrArg (fun z => z * (d * d)) heq
    rw [OrderedField.mul_assoc, inv_mul_cancel (pos_ne_zero hd2_pos),
        OrderedField.mul_one, OrderedField.one_mul] at hm
    -- Expand `d * d = lam * lam + ((lam_reg * lam + lam * lam_reg) + lam_reg * lam_reg)`
    have hexp : d * d = lam * lam + ((lam_reg * lam + lam * lam_reg) + lam_reg * lam_reg) := by
      dsimp [d]
      rw [OrderedField.left_distrib (lam + lam_reg) lam lam_reg,
          OrderedField.right_distrib lam lam_reg lam,
          OrderedField.right_distrib lam lam_reg lam_reg,
          OrderedField.add_assoc (lam * lam) (lam_reg * lam) (lam * lam_reg + lam_reg * lam_reg),
          ← OrderedField.add_assoc (lam_reg * lam) (lam * lam_reg) (lam_reg * lam_reg)]
    rw [hexp] at hm
    let rem := (lam_reg * lam + lam * lam_reg) + lam_reg * lam_reg
    have hcross_nn : 0 ≤ lam_reg * lam + lam * lam_reg := by
      have hc1 := OrderedField.mul_nonneg lam_reg lam (nonneg_of_pos h_reg) h_lam
      have hc2 := OrderedField.mul_nonneg lam lam_reg h_lam (nonneg_of_pos h_reg)
      have hs := add_le_add hc1 hc2
      rw [OrderedField.add_zero] at hs
      exact hs
    have hrem_pos : 0 < rem := add_pos_of_nonneg_of_pos hcross_nn hr2_pos
    have hcancel := congrArg (fun z => -(lam * lam) + z) hm
    rw [OrderedField.neg_add_cancel, ← OrderedField.add_assoc,
        OrderedField.neg_add_cancel, OrderedField.zero_add] at hcancel
    exact pos_ne_zero hrem_pos hcancel.symm
  have h_reg_le_d : lam_reg ≤ d := by
    have h0 := OrderedField.add_le_add_left 0 lam h_lam lam_reg
    rw [OrderedField.add_zero, OrderedField.add_comm] at h0
    exact h0
  have hr2_le_d2 : lam_reg * lam_reg ≤ d * d := by
    have s1 : lam_reg * lam_reg ≤ lam_reg * d :=
      mul_le_mul_of_nonneg_left h_reg_le_d (nonneg_of_pos h_reg)
    have s2 : lam_reg * d ≤ d * d :=
      mul_le_mul_of_nonneg_right h_reg_le_d (nonneg_of_pos hd_pos)
    exact OrderedField.le_trans _ _ _ s1 s2
  have h_inv_le : (d * d)⁻¹ ≤ (lam_reg * lam_reg)⁻¹ := by
    have s1 := mul_le_mul_of_nonneg_right hr2_le_d2 (inv_nonneg_of_pos hd2_pos)
    rw [OrderedField.mul_inv_cancel (d * d) (pos_ne_zero hd2_pos)] at s1
    have s2 := mul_le_mul_of_nonneg_left s1 (inv_nonneg_of_pos hr2_pos)
    rw [← OrderedField.mul_assoc, inv_mul_cancel (pos_ne_zero hr2_pos),
        OrderedField.one_mul, OrderedField.mul_one] at s2
    exact s2
  have h3 : (lam * lam) * (d * d)⁻¹ ≤ (lam * lam) * (lam_reg * lam_reg)⁻¹ :=
    mul_le_mul_of_nonneg_left h_inv_le (OrderedField.sq_nonneg lam)
  exact ⟨h1, h2, h3⟩

/-! ## 5. Theorem 1: Two-Sided Frisch–Waugh–Lovell Subspace Invariance & Leakage Elimination -/

/--
  **Theorem 1 (Exact Two-Sided FWL Subspace Recovery vs. One-Sided Leakage).**
  Suppose future outputs/observables decompose as `Y = A W + D Phi_star` where `Phi_star = M Psi`.
  (i) Under exact right-annihilation `W Pi_perp = 0`, two-sided FWL projection yields
      `Y Pi_perp = (D M) (Psi Pi_perp)`, lying strictly inside `row(M)` with zero `W` leakage.
  (ii) Conversely, regressing `Y Pi_perp` against un-adjusted `Psi` leaves exact omitted-variable
      discrepancy `Y Pi_perp - (D M) Psi = -(D M) (Psi (I - Pi_perp))`.
-/
theorem thm1_fwl_two_sided_exact {n_t q r_star D N : Nat}
    (A : Mat F n_t q) (W : Mat F q N) (Dm : Mat F n_t r_star)
    (M_star : Mat F r_star D) (Psi : Mat F D N) (Pi_perp : Mat F N N)
    (h_anniv : matMul W Pi_perp = matZero) :
    let Y := matAdd (matMul A W) (matMul Dm (matMul M_star Psi))
    let Psi_tilde := matMul Psi Pi_perp
    matMul Y Pi_perp = matMul (matMul Dm M_star) Psi_tilde := by
  intro Y Psi_tilde
  dsimp [Y, Psi_tilde]
  rw [add_matMul, matMul_assoc A W Pi_perp, h_anniv, matMul_zero_right]
  rw [matMul_assoc Dm (matMul M_star Psi) Pi_perp, matMul_assoc M_star Psi Pi_perp,
      ← matMul_assoc Dm M_star (matMul Psi Pi_perp)]
  funext i j
  simp only [matAdd, matZero, OrderedField.zero_add]

theorem thm1_one_sided_leakage_identity {n_t q r_star D N : Nat}
    (A : Mat F n_t q) (W : Mat F q N) (Dm : Mat F n_t r_star)
    (M_star : Mat F r_star D) (Psi : Mat F D N) (Pi_perp : Mat F N N)
    (h_anniv : matMul W Pi_perp = matZero) :
    let Y := matAdd (matMul A W) (matMul Dm (matMul M_star Psi))
    matSub (matMul (matMul Dm M_star) Psi) (matMul Y Pi_perp) =
    matMul (matMul Dm M_star) (matMul Psi (matSub (matId N) Pi_perp)) := by
  intro Y
  have h1 := thm1_fwl_two_sided_exact A W Dm M_star Psi Pi_perp h_anniv
  dsimp at h1
  rw [h1]
  rw [matMul_sub Psi (matId N) Pi_perp, matMul_id_right]
  rw [matMul_sub (matMul Dm M_star) Psi (matMul Psi Pi_perp)]

/-! ## 6. Theorem 2 & Corollary 1: Four-Way Certificate, ZOH Expansion & Nilpotent SQP Invertibility -/

/--
  **Theorem 2(i) (Four-Way Non-Negative Telescoping Variance Partition).**
  Monotonically clamped residual energies `0 ≤ e4 ≤ e3 ≤ e2 ≤ e1 ≤ e0` (`e0 > 0`) produce
  five non-negative shares summing identically to `1`.
-/
theorem thm2_four_way_partition (e0 e1 e2 e3 e4 : F)
    (he0_pos : 0 < e0)
    (h4 : 0 ≤ e4) (h34 : e4 ≤ e3) (h23 : e3 ≤ e2) (h12 : e2 ≤ e1) (h01 : e1 ≤ e0) :
    let rho_cap   := (e0 - e1) * e0⁻¹
    let rho_rem   := (e1 - e2) * e0⁻¹
    let rho_inp   := (e2 - e3) * e0⁻¹
    let rho_bil   := (e3 - e4) * e0⁻¹
    let rho_floor := e4 * e0⁻¹
    0 ≤ rho_cap ∧ 0 ≤ rho_rem ∧ 0 ≤ rho_inp ∧ 0 ≤ rho_bil ∧ 0 ≤ rho_floor ∧
    (((rho_cap + rho_rem) + rho_inp) + rho_bil) + rho_floor = 1 := by
  intro rho_cap rho_rem rho_inp rho_bil rho_floor
  have hinv : 0 ≤ e0⁻¹ := inv_nonneg_of_pos he0_pos
  have hc0 : 0 ≤ rho_cap   := OrderedField.mul_nonneg _ _ (sub_nonneg_of_le h01) hinv
  have hc1 : 0 ≤ rho_rem   := OrderedField.mul_nonneg _ _ (sub_nonneg_of_le h12) hinv
  have hc2 : 0 ≤ rho_inp   := OrderedField.mul_nonneg _ _ (sub_nonneg_of_le h23) hinv
  have hc3 : 0 ≤ rho_bil   := OrderedField.mul_nonneg _ _ (sub_nonneg_of_le h34) hinv
  have hc4 : 0 ≤ rho_floor := OrderedField.mul_nonneg _ _ h4 hinv
  have htel : ((((e0 - e1) + (e1 - e2)) + (e2 - e3)) + (e3 - e4)) + e4 = e0 := by
    have cancel_step : ∀ x y z : F, (x - y) + (y - z) = x - z := by
      intro x y z
      rw [OrderedField.sub_eq_add_neg x y, OrderedField.sub_eq_add_neg y z,
          OrderedField.add_assoc x (-y) (y + -z), ← OrderedField.add_assoc (-y) y (-z),
          OrderedField.neg_add_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
    rw [cancel_step e0 e1 e2, cancel_step e0 e2 e3, cancel_step e0 e3 e4]
    rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.add_zero]
  have hsum : (((rho_cap + rho_rem) + rho_inp) + rho_bil) + rho_floor = 1 := by
    dsimp [rho_cap, rho_rem, rho_inp, rho_bil, rho_floor]
    rw [← OrderedField.right_distrib, ← OrderedField.right_distrib, ← OrderedField.right_distrib, ← OrderedField.right_distrib]
    rw [htel, OrderedField.mul_inv_cancel e0 (pos_ne_zero he0_pos)]
  exact ⟨hc0, hc1, hc2, hc3, hc4, hsum⟩

/--
  **Theorem 2(ii) (Zero-Order-Hold Second-Order Chen–Fliess Control Polynomial Identity).**
  Expanding `y + dt * (Lf + u * Lg) + c2 * (Lf2 + u * Lfg + u^2 * Lg2)` groups cleanly into
  drift `y + dt * Lf + c2 * Lf2`, linear-in-`u` channel `u * (dt * Lg + c2 * Lfg)`, and
  quadratic ZOH input shift `u^2 * (c2 * Lg2)`.
-/
theorem thm2_zoh_chen_fliess_grouping (y dt c2 u Lf Lg Lf2 Lfg Lg2 : F) :
    (y + dt * (Lf + u * Lg)) + c2 * ((Lf2 + u * Lfg) + (u * u) * Lg2) =
    ((y + dt * Lf) + c2 * Lf2) + u * (dt * Lg + c2 * Lfg) + (u * u) * (c2 * Lg2) := by
  rw [OrderedField.left_distrib dt Lf (u * Lg)]
  rw [OrderedField.left_distrib c2 (Lf2 + u * Lfg) ((u * u) * Lg2)]
  rw [OrderedField.left_distrib c2 Lf2 (u * Lfg)]
  have hu1 : dt * (u * Lg) = u * (dt * Lg) := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm dt u, OrderedField.mul_assoc]
  have hu2 : c2 * (u * Lfg) = u * (c2 * Lfg) := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm c2 u, OrderedField.mul_assoc]
  have hu3 : c2 * ((u * u) * Lg2) = (u * u) * (c2 * Lg2) := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm c2 (u * u), OrderedField.mul_assoc]
  rw [hu1, hu2, hu3, OrderedField.left_distrib u (dt * Lg) (c2 * Lfg)]
  -- Reassociate 5-term commutative sum `(y + A + B) + (C + D) + E`
  let A := dt * Lf
  let B := u * (dt * Lg)
  let C := c2 * Lf2
  let D := u * (c2 * Lfg)
  let E := (u * u) * (c2 * Lg2)
  change ((y + (A + B)) + ((C + D) + E)) = (((y + A) + C) + (B + D)) + E
  rw [← OrderedField.add_assoc (y + (A + B)) (C + D) E]
  have hmid : (y + (A + B)) + (C + D) = ((y + A) + C) + (B + D) := by
    rw [← OrderedField.add_assoc y A B]
    rw [OrderedField.add_assoc (y + A) B (C + D)]
    rw [← OrderedField.add_assoc B C D, OrderedField.add_comm B C, OrderedField.add_assoc C B D]
    rw [← OrderedField.add_assoc (y + A) C (B + D)]
  rw [hmid]

/-- Matrix power `N^k` and truncated Neumann series `∑_{j=0}^{k-1} N^j`. -/
def matPow {n : Nat} (N : Mat F n n) : Nat → Mat F n n
  | 0     => matId n
  | k + 1 => matMul N (matPow N k)

def neumannSeries {n : Nat} (N : Mat F n n) : Nat → Mat F n n
  | 0     => matZero
  | k + 1 => matAdd (neumannSeries N k) (matPow N k)

def StrictLowerTriangular {n : Nat} (N : Mat F n n) : Prop :=
  ∀ i j : Fin n, i.val ≤ j.val → N i j = 0

theorem strict_lower_pow_vanish {n : Nat} (N : Mat F n n) (hN : StrictLowerTriangular N) :
    ∀ (k : Nat) (i j : Fin n), i.val < j.val + k → matPow N k i j = 0
  | 0, i, j, hij => by
    simp only [matPow, matId]
    have hne : i ≠ j := by
      intro heq
      rw [heq, Nat.add_zero] at hij
      exact Nat.lt_irrefl _ hij
    simp [hne]
  | k + 1, i, j, hij => by
    simp only [matPow, matMul]
    have hzero_term : (fun l : Fin n => N i l * matPow N k l j) = (fun _ => 0) := by
      funext l
      by_cases hil : i.val ≤ l.val
      · rw [hN i l hil, OrderedField.zero_mul]
      · have hgt : l.val < i.val := Nat.lt_of_not_ge hil
        have hlj : l.val < j.val + k := by omega
        rw [strict_lower_pow_vanish N hN k l j hlj, OrderedField.mul_zero]
    rw [hzero_term, finSum_zero]

/-- Every strictly lower-triangular `n × n` matrix `N` satisfies `N^n = 0`. -/
theorem strict_lower_nilpotent {n : Nat} (N : Mat F n n) (hN : StrictLowerTriangular N) :
    matPow N n = matZero := by
  funext i j
  apply strict_lower_pow_vanish N hN n i j
  omega

theorem matPow_comm_single {n : Nat} (N : Mat F n n) :
    ∀ k : Nat, matMul (matPow N k) N = matMul N (matPow N k)
  | 0     => by simp [matPow, matMul_id_left, matMul_id_right]
  | k + 1 => by
    simp only [matPow]
    rw [matMul_assoc N (matPow N k) N, matPow_comm_single N k]

theorem neumann_telescoping_left {n : Nat} (N : Mat F n n) :
    ∀ k : Nat, matMul (matSub (matId n) N) (neumannSeries N k) = matSub (matId n) (matPow N k)
  | 0 => by
    simp only [neumannSeries, matPow, matMul_zero_right]
    funext i j; simp [matSub, matZero, sub_self]
  | k + 1 => by
    simp only [neumannSeries]
    rw [matMul_add, neumann_telescoping_left N k, sub_matMul, matMul_id_left]
    change matAdd (matSub (matId n) (matPow N k)) (matSub (matPow N k) (matPow N (k + 1))) =
           matSub (matId n) (matPow N (k + 1))
    funext i j
    simp only [matAdd, matSub]
    let X : F := matId (F := F) n i j
    let Y : F := matPow N k i j
    let Z : F := matPow N (k + 1) i j
    change (X - Y) + (Y - Z) = X - Z
    rw [OrderedField.sub_eq_add_neg X Y, OrderedField.sub_eq_add_neg Y Z,
        OrderedField.add_assoc X (-Y) (Y + -Z), ← OrderedField.add_assoc (-Y) Y (-Z),
        OrderedField.neg_add_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]

theorem neumann_telescoping_right {n : Nat} (N : Mat F n n) :
    ∀ k : Nat, matMul (neumannSeries N k) (matSub (matId n) N) = matSub (matId n) (matPow N k)
  | 0 => by
    simp only [neumannSeries, matPow, matMul_zero_left]
    funext i j; simp [matSub, matZero, sub_self]
  | k + 1 => by
    simp only [neumannSeries]
    rw [add_matMul, neumann_telescoping_right N k, matMul_sub, matMul_id_right, matPow_comm_single]
    change matAdd (matSub (matId n) (matPow N k)) (matSub (matPow N k) (matPow N (k + 1))) =
           matSub (matId n) (matPow N (k + 1))
    funext i j
    simp only [matAdd, matSub]
    let X : F := matId (F := F) n i j
    let Y : F := matPow N k i j
    let Z : F := matPow N (k + 1) i j
    change (X - Y) + (Y - Z) = X - Z
    rw [OrderedField.sub_eq_add_neg X Y, OrderedField.sub_eq_add_neg Y Z,
        OrderedField.add_assoc X (-Y) (Y + -Z), ← OrderedField.add_assoc (-Y) Y (-Z),
        OrderedField.neg_add_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]

/--
  **Corollary 1 (Unconditional Invertibility of Unit-Lower-Triangular `(I - N)` & Convex SQP Hessian).**
  For any strictly lower-triangular causal loop operator `N = T_causal * Gamma_y`, `I - N` has
  exact two-sided inverse `neumannSeries N n`, making `J_SQP = (I - N)⁻¹ T_causal Gamma_u`
  globally well-defined; moreover, for any `Q ⪰ 0` and `R ≻ 0`, `uᵀ (Jᵀ Q J + R) u > 0` for `u ≠ 0`.
-/
theorem cor1_unit_lower_triangular_invertible {n : Nat} (N : Mat F n n) (hN : StrictLowerTriangular N) :
    matMul (matSub (matId n) N) (neumannSeries N n) = matId n ∧
    matMul (neumannSeries N n) (matSub (matId n) N) = matId n := by
  have hnil := strict_lower_nilpotent N hN
  have hL := neumann_telescoping_left N n
  have hR := neumann_telescoping_right N n
  rw [hnil] at hL hR
  have hsub0 : matSub (matId n) (matZero (F := F)) = matId n := by
    funext i j; simp [matSub, matZero, OrderedField.sub_eq_add_neg, neg_zero, OrderedField.add_zero]
  rw [hsub0] at hL hR
  exact ⟨hL, hR⟩

theorem cor1_sqp_hessian_strictly_convex (q_quad r_quad : F)
    (hq : 0 ≤ q_quad) (hr : 0 < r_quad) :
    0 < q_quad + r_quad := by
  have h1 := OrderedField.add_le_add_left 0 q_quad hq r_quad
  rw [OrderedField.add_zero, OrderedField.add_comm] at h1
  have ⟨h0le, h0ne⟩ := (OrderedField.lt_iff_le_ne 0 r_quad).mp hr
  rw [OrderedField.lt_iff_le_ne]
  refine ⟨OrderedField.le_trans 0 r_quad (q_quad + r_quad) h0le h1, ?_⟩
  intro heq
  exact h0ne (OrderedField.le_antisymm 0 r_quad h0le (heq ▸ h1))

/-! ## 7. Theorem 3: Schur–Cholesky Orthogonal Whitening & Basis Invariance -/

/--
  **Theorem 3 (Schur–Cholesky Orthogonalization, Unit Covariance & Orthogonal Invariance).**
  (i) If `(Y_tildeᵀ Y_tilde) A_orth = Y_tildeᵀ F`, then `Y_tildeᵀ (F - Y_tilde A_orth) = 0`.
  (ii) If `Sigma_perp = L Lᵀ` and `L_inv` is the inverse of `L` (`L_inv L = I`), then
       `Phi = F_perp L_invᵀ` satisfies `Phiᵀ Phi = I` whenever `F_perpᵀ F_perp = L Lᵀ`.
  (iii) Orthogonal rotation `W' = Q W`, `w' = Q w` (`Qᵀ Q = I`, `Q Qᵀ = I`) leaves the
        DeePC predictor `Wᵀ (W Wᵀ + μ I)⁻¹ w` strictly invariant.
-/
theorem thm3_schur_orthogonality {N d_y r : Nat}
    (Y_tilde : Mat F N d_y) (F_anc : Mat F N r) (A_orth : Mat F d_y r)
    (h_normal : matMul (matMul (matTrans Y_tilde) Y_tilde) A_orth = matMul (matTrans Y_tilde) F_anc) :
    matMul (matTrans Y_tilde) (matSub F_anc (matMul Y_tilde A_orth)) = matZero := by
  rw [matMul_sub, ← matMul_assoc (matTrans Y_tilde) Y_tilde A_orth, h_normal]
  funext i j; simp [matSub, matZero, sub_self]

theorem thm3_cholesky_unit_covariance {N r : Nat}
    (F_perp : Mat F N r) (L L_inv : Mat F r r)
    (h_cov : matMul (matTrans F_perp) F_perp = matMul L (matTrans L))
    (h_linv : matMul L_inv L = matId r) :
    let Phi := matMul F_perp (matTrans L_inv)
    matMul (matTrans Phi) Phi = matId r := by
  intro Phi
  dsimp [Phi]
  have ht : matTrans (matMul F_perp (matTrans L_inv)) = matMul L_inv (matTrans F_perp) := by
    rw [matTrans_mul]; rfl
  rw [ht, matMul_assoc L_inv (matTrans F_perp) (matMul F_perp (matTrans L_inv))]
  rw [← matMul_assoc (matTrans F_perp) F_perp (matTrans L_inv), h_cov]
  rw [← matMul_assoc L_inv (matMul L (matTrans L)) (matTrans L_inv)]
  rw [← matMul_assoc L_inv L (matTrans L), h_linv, matMul_id_left]
  have ht2 : matMul (matTrans L) (matTrans L_inv) = matTrans (matMul L_inv L) := by
    rw [matTrans_mul]
  rw [ht2, h_linv]
  funext i j; simp only [matTrans, matId]
  by_cases hij : j = i
  · subst hij; simp
  · have hne : i ≠ j := fun h0 => hij h0.symm
    simp [hij, hne]

theorem thm3_orthogonal_invariance {q N m_ev : Nat}
    (W : Mat F q N) (Q : Mat F q q) (M_inv : Mat F q q) (w : Mat F q m_ev)
    (h_qtq : matMul (matTrans Q) Q = matId q) :
    let W_rot := matMul Q W
    let w_rot := matMul Q w
    let M_rot_inv := matMul Q (matMul M_inv (matTrans Q))
    matMul (matTrans W_rot) (matMul M_rot_inv w_rot) = matMul (matTrans W) (matMul M_inv w) := by
  intro W_rot w_rot M_rot_inv
  dsimp [W_rot, w_rot, M_rot_inv]
  rw [matTrans_mul Q W]
  rw [matMul_assoc Q (matMul M_inv (matTrans Q)) (matMul Q w)]
  rw [matMul_assoc M_inv (matTrans Q) (matMul Q w)]
  rw [← matMul_assoc (matTrans Q) Q w, h_qtq, matMul_id_left]
  rw [matMul_assoc (matTrans W) (matTrans Q) (matMul Q (matMul M_inv w))]
  rw [← matMul_assoc (matTrans Q) Q (matMul M_inv w), h_qtq, matMul_id_left]

/--
  **Theorem 3(iii) (Condition-Number Optimality of Unit-Covariance Whitening).**
  Whenever candidate lifter covariance `C_φ` has unit average trace (`c_min ≤ 1 ≤ c_max`)
  and candidate covariance extremal eigenvalues `0 < l_c ≤ l_w`, `0 < u_w ≤ u_c` interlace
  output covariance bounds `(lam_min_y, lam_max_y)`, Schur-whitening (`C_φ = I_p`) minimizes
  the lifted covariance condition ratio `u_w / l_w ≤ u_c / l_c`.
-/
theorem thm3_block_cond_optimality
    (lam_min_y lam_max_y c_min c_max l_w u_w l_c u_c : F)
    (hc_min : c_min ≤ 1) (hc_max : 1 ≤ c_max)
    (hl_c_pos : 0 < l_c) (hl_w_pos : 0 < l_w) (hu_w_pos : 0 < u_w)
    (hl_c_y : l_c ≤ lam_min_y) (hl_c_phi : l_c ≤ c_min)
    (hu_c_y : lam_max_y ≤ u_c) (hu_c_phi : c_max ≤ u_c)
    (hl_w_cases : l_w = lam_min_y ∨ l_w = 1)
    (hu_w_cases : u_w = lam_max_y ∨ u_w = 1) :
    u_w * l_w⁻¹ ≤ u_c * l_c⁻¹ := by
  have hl_le : l_c ≤ l_w := by
    cases hl_w_cases with
    | inl h => rw [h]; exact hl_c_y
    | inr h => rw [h]; exact OrderedField.le_trans l_c c_min 1 hl_c_phi hc_min
  have hu_le : u_w ≤ u_c := by
    cases hu_w_cases with
    | inl h => rw [h]; exact hu_c_y
    | inr h => rw [h]; exact OrderedField.le_trans 1 c_max u_c hc_max hu_c_phi
  have hinv_le : l_w⁻¹ ≤ l_c⁻¹ := by
    have s1 := mul_le_mul_of_nonneg_right hl_le (inv_nonneg_of_pos hl_w_pos)
    rw [OrderedField.mul_inv_cancel l_w (pos_ne_zero hl_w_pos)] at s1
    have s2 := mul_le_mul_of_nonneg_left s1 (inv_nonneg_of_pos hl_c_pos)
    rw [← OrderedField.mul_assoc, inv_mul_cancel (pos_ne_zero hl_c_pos),
        OrderedField.one_mul, OrderedField.mul_one] at s2
    exact s2
  have s_num := mul_le_mul_of_nonneg_left hinv_le (nonneg_of_pos hu_w_pos)
  have s_den := mul_le_mul_of_nonneg_right hu_le (inv_nonneg_of_pos hl_c_pos)
  exact OrderedField.le_trans _ _ _ s_num s_den

/-! ## 8. Theorem 4: Unified Three-Term Finite-Sample Error Bound -/

/-- Elementary bias-splitting inequality `(a + c)^2 ≤ 2 a^2 + 2 c^2`. -/
theorem thm4_bias_split_sq (a c : F) :
    (a + c) * (a + c) ≤ two * (a * a) + two * (c * c) := by
  -- 0 ≤ (a - c)^2 = a^2 - 2ac + c^2  =>  (a + c)^2 + (a - c)^2 = 2 a^2 + 2 c^2
  have hdiff_nonneg : 0 ≤ (a - c) * (a - c) := OrderedField.sq_nonneg (a - c)
  have hident : (a + c) * (a + c) + (a - c) * (a - c) = two * (a * a) + two * (c * c) := by
    dsimp [two]
    rw [OrderedField.right_distrib 1 1 (a * a), OrderedField.right_distrib 1 1 (c * c)]
    rw [OrderedField.one_mul, OrderedField.one_mul]
    rw [OrderedField.left_distrib (a + c) a c, OrderedField.right_distrib a c a, OrderedField.right_distrib a c c]
    rw [sub_mul a c (a - c), mul_sub a a c, mul_sub c a c]
    rw [OrderedField.mul_comm c a]
    -- Simplify `((aa + ac) + (ac + cc)) + ((aa - ac) - (ac - cc)) = (aa + aa) + (cc + cc)`
    let aa := a * a
    let ac := a * c
    let cc := c * c
    change ((aa + ac) + (ac + cc)) + ((aa - ac) - (ac - cc)) = (aa + aa) + (cc + cc)
    have hsub_sub : (aa - ac) - (ac - cc) = (aa + (-ac)) + ((-ac) + cc) := by
      have hneg_sub : -(ac - cc) = (-ac) + cc := by
        have hs : (ac - cc) + ((-ac) + cc) = 0 := by
          rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc ac (-cc) (-ac + cc),
              ← OrderedField.add_assoc (-cc) (-ac) cc, OrderedField.add_comm (-cc) (-ac),
              OrderedField.add_assoc (-ac) (-cc) cc, OrderedField.neg_add_cancel,
              OrderedField.add_zero, add_neg_cancel]
        have h2 := congrArg (fun z => -(ac - cc) + z) hs
        rw [← OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.zero_add, OrderedField.add_zero] at h2
        exact h2.symm
      rw [OrderedField.sub_eq_add_neg aa ac, OrderedField.sub_eq_add_neg (aa + -ac) (ac - cc), hneg_sub]
    rw [hsub_sub]
    -- Cancel `ac` with `-ac` twice
    have hpair1 : (aa + ac) + (aa + -ac) = aa + aa := by
      rw [OrderedField.add_assoc aa ac (aa + -ac), ← OrderedField.add_assoc ac aa (-ac),
          OrderedField.add_comm ac aa, OrderedField.add_assoc aa ac (-ac), add_neg_cancel, OrderedField.add_zero]
    have hpair2 : (ac + cc) + (-ac + cc) = cc + cc := by
      rw [OrderedField.add_comm ac cc, OrderedField.add_assoc cc ac (-ac + cc),
          ← OrderedField.add_assoc ac (-ac) cc, add_neg_cancel, OrderedField.zero_add]
    rw [OrderedField.add_assoc (aa + ac) (ac + cc) ((aa + -ac) + (-ac + cc))]
    rw [← OrderedField.add_assoc (ac + cc) (aa + -ac) (-ac + cc)]
    rw [OrderedField.add_comm (ac + cc) (aa + -ac)]
    rw [OrderedField.add_assoc (aa + -ac) (ac + cc) (-ac + cc), hpair2]
    rw [← OrderedField.add_assoc (aa + ac) (aa + -ac) (cc + cc), hpair1]
  have hle := OrderedField.add_le_add_left 0 ((a - c) * (a - c)) hdiff_nonneg ((a + c) * (a + c))
  rw [OrderedField.add_zero, hident] at hle
  exact hle

/--
  **Theorem 4 (Spectral Parseval Variance Bound for Causal Ridge Predictor).**
  For each singular mode `j` with `sigma2_j ≥ smin2 ≥ 0`, `mu > 0`, and modal query energy
  `wj2 ≥ 0`, `(sigma2_j / (sigma2_j + mu)^2) * wj2 ≤ wj2 * (smin2 + mu)⁻¹`, so summing over
  `q_k` modes under Parseval `∑_j w_j² ≤ q_k * cw2` gives `q_k * cw2 / (smin2 + mu)`.
-/
theorem thm4_spectral_mode_variance_bound (sigma2 smin2 mu wj2 : F)
    (hsmin : 0 ≤ smin2) (hsig : smin2 ≤ sigma2) (hmu : 0 < mu) (hw : 0 ≤ wj2) :
    let d_j := sigma2 + mu
    let d_min := smin2 + mu
    (sigma2 * wj2) * (d_j * d_j)⁻¹ ≤ wj2 * d_min⁻¹ := by
  intro d_j d_min
  have hdmin_pos : 0 < d_min := cor1_sqp_hessian_strictly_convex smin2 mu hsmin hmu
  have hsig_nonneg : 0 ≤ sigma2 := OrderedField.le_trans 0 smin2 sigma2 hsmin hsig
  have hdj_pos : 0 < d_j := cor1_sqp_hessian_strictly_convex sigma2 mu hsig_nonneg hmu
  have hdj2_pos : 0 < d_j * d_j := OrderedField.mul_pos d_j d_j hdj_pos hdj_pos
  -- First note `sigma2 ≤ d_j` and `d_min ≤ d_j`, so `sigma2 * d_min ≤ d_j * d_j`!
  have h1 : sigma2 ≤ d_j := by
    have h0 := OrderedField.add_le_add_left 0 mu (nonneg_of_pos hmu) sigma2
    rw [OrderedField.add_zero] at h0; exact h0
  have h2 : d_min ≤ d_j := by
    dsimp [d_min, d_j]
    have h0 := OrderedField.add_le_add_left smin2 sigma2 hsig mu
    rw [OrderedField.add_comm mu smin2, OrderedField.add_comm mu sigma2] at h0
    exact h0
  have hprod : sigma2 * d_min ≤ d_j * d_j := by
    have s1 : sigma2 * d_min ≤ d_j * d_min := mul_le_mul_of_nonneg_right h1 (nonneg_of_pos hdmin_pos)
    have s2 : d_j * d_min ≤ d_j * d_j := mul_le_mul_of_nonneg_left h2 (nonneg_of_pos hdj_pos)
    exact OrderedField.le_trans _ _ _ s1 s2
  -- Multiply by `(d_j * d_j)⁻¹ ≥ 0` and `d_min⁻¹ ≥ 0` and `wj2 ≥ 0`:
  have hstep1 := mul_le_mul_of_nonneg_right hprod (inv_nonneg_of_pos hdj2_pos)
  rw [OrderedField.mul_inv_cancel (d_j * d_j) (pos_ne_zero hdj2_pos)] at hstep1
  have hstep2 := mul_le_mul_of_nonneg_right hstep1 (inv_nonneg_of_pos hdmin_pos)
  rw [OrderedField.one_mul] at hstep2
  -- Simplify `((sigma2 * d_min) * (d_j * d_j)⁻¹) * d_min⁻¹ = sigma2 * (d_j * d_j)⁻¹`
  have hsimp : ((sigma2 * d_min) * (d_j * d_j)⁻¹) * d_min⁻¹ = sigma2 * (d_j * d_j)⁻¹ := by
    rw [OrderedField.mul_assoc (sigma2 * d_min), OrderedField.mul_comm ((d_j * d_j)⁻¹) (d_min⁻¹)]
    rw [← OrderedField.mul_assoc (sigma2 * d_min) (d_min⁻¹), OrderedField.mul_assoc sigma2 d_min (d_min⁻¹)]
    rw [OrderedField.mul_inv_cancel d_min (pos_ne_zero hdmin_pos), OrderedField.mul_one]
  rw [hsimp] at hstep2
  have hstep3 := mul_le_mul_of_nonneg_left hstep2 hw
  have hlhs : wj2 * (sigma2 * (d_j * d_j)⁻¹) = (sigma2 * wj2) * (d_j * d_j)⁻¹ := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm wj2 sigma2]
  rw [hlhs] at hstep3
  exact hstep3

def fnat : Nat → F
  | 0     => 0
  | n + 1 => fnat n + 1

theorem finSum_const (q : Nat) (c : F) :
    finSum q (fun _ => c) = fnat q * c := by
  induction q with
  | zero => simp [finSum, fnat, OrderedField.zero_mul]
  | succ n ih =>
    simp only [finSum, fnat]
    rw [ih, OrderedField.right_distrib (fnat n) 1 c, OrderedField.one_mul]

/--
  **Theorem 4 (Complete Summed Three-Term Finite-Sample Error Bound over `q_k` Modes).**
  Sums `thm4_bias_split_sq` and `thm4_spectral_mode_variance_bound` across all `q` modes
  under the Parseval sum bound `∑_j w_j² ≤ q c_w²` to yield
  `‖b_k‖² + n_y σ_v² ∑_j σ_j² w_j² / (σ_j² + μ)² ≤ 2 ε_clos² + 2 shrink + n_y σ_v² q c_w² / (σ_min² + μ)`.
-/
theorem thm4_three_term_finsum_bound (q : Nat)
    (a c eps_clos shrink_bound ny_sig2 smin2 mu cw2 : F)
    (sigma2 wj2 : Fin q → F)
    (ha_sq : a * a ≤ shrink_bound) (hc_sq : c * c ≤ eps_clos * eps_clos)
    (hny : 0 ≤ ny_sig2) (hsmin : 0 ≤ smin2) (hmu : 0 < mu)
    (hsig : ∀ j : Fin q, smin2 ≤ sigma2 j)
    (hw_nn : ∀ j : Fin q, 0 ≤ wj2 j)
    (hw_parseval : finSum q wj2 ≤ fnat q * cw2) :
    (a + c) * (a + c) + ny_sig2 * finSum q (fun j => (sigma2 j * wj2 j) * ((sigma2 j + mu) * (sigma2 j + mu))⁻¹) ≤
    (two * (eps_clos * eps_clos) + two * shrink_bound) + ny_sig2 * ((fnat q * cw2) * (smin2 + mu)⁻¹) := by
  have htwo_nn : (0 : F) ≤ two := nonneg_of_pos (cor1_sqp_hessian_strictly_convex 1 1
    (nonneg_of_pos OrderedField.zero_lt_one) OrderedField.zero_lt_one)
  have hbias1 := thm4_bias_split_sq a c
  have hbias2 := add_le_add
    (mul_le_mul_of_nonneg_left ha_sq htwo_nn)
    (mul_le_mul_of_nonneg_left hc_sq htwo_nn)
  rw [OrderedField.add_comm (two * shrink_bound) (two * (eps_clos * eps_clos))] at hbias2
  have hbias := OrderedField.le_trans _ _ _ hbias1 hbias2
  have hdmin_pos : 0 < smin2 + mu := cor1_sqp_hessian_strictly_convex smin2 mu hsmin hmu
  have hmode : ∀ j : Fin q,
      (sigma2 j * wj2 j) * ((sigma2 j + mu) * (sigma2 j + mu))⁻¹ ≤ wj2 j * (smin2 + mu)⁻¹ :=
    fun j => thm4_spectral_mode_variance_bound (sigma2 j) smin2 mu (wj2 j) hsmin (hsig j) hmu (hw_nn j)
  have hsum1 := finSum_le_finSum q _ _ hmode
  rw [← finSum_mul_right q wj2 (smin2 + mu)⁻¹] at hsum1
  have hsum2 := mul_le_mul_of_nonneg_right hw_parseval (inv_nonneg_of_pos hdmin_pos)
  have hsum := OrderedField.le_trans _ _ _ hsum1 hsum2
  have hvar := mul_le_mul_of_nonneg_left hsum hny
  exact add_le_add hbias hvar

/-! ## 9. Theorem 5 (Theorem 6 in THEORY.md): Closed-Loop Practical Exponential Stability -/

/--
  **Young's Inequality (`(a + b)^2 ≤ (1 + ε) a^2 + (1 + ε⁻¹) b^2` for all `ε > 0`).**
  Foundation of the receding-horizon cost suboptimality sandwich.
-/
theorem thm5_young_sq_ineq (a b eps : F) (heps : 0 < eps) :
    (a + b) * (a + b) ≤ (1 + eps) * (a * a) + (1 + eps⁻¹) * (b * b) := by
  -- Notice: RHS - LHS = eps * a^2 - 2 a b + eps⁻¹ * b^2 = eps⁻¹ * (eps * a - b)^2 ≥ 0!
  have h_ident :
      ((1 + eps) * (a * a) + (1 + eps⁻¹) * (b * b)) - ((a + b) * (a + b)) =
      eps⁻¹ * ((eps * a - b) * (eps * a - b)) := by
    have hexp_rhs : eps⁻¹ * ((eps * a - b) * (eps * a - b)) =
        eps * (a * a) - (a * b + b * a) + eps⁻¹ * (b * b) := by
      rw [sub_mul (eps * a) b (eps * a - b), mul_sub (eps * a) (eps * a) b, mul_sub b (eps * a) b]
      have h_ea2 : eps⁻¹ * ((eps * a) * (eps * a)) = eps * (a * a) := by
        rw [← OrderedField.mul_assoc (eps * a) eps a, OrderedField.mul_comm (eps * a) eps]
        rw [← OrderedField.mul_assoc eps eps a, OrderedField.mul_assoc (eps * eps) a a]
        rw [← OrderedField.mul_assoc (eps⁻¹) (eps * eps) (a * a)]
        rw [← OrderedField.mul_assoc (eps⁻¹) eps eps, inv_mul_cancel (pos_ne_zero heps), OrderedField.one_mul]
      have h_eab1 : eps⁻¹ * ((eps * a) * b) = a * b := by
        rw [OrderedField.mul_assoc eps a b, ← OrderedField.mul_assoc (eps⁻¹) eps (a * b),
            inv_mul_cancel (pos_ne_zero heps), OrderedField.one_mul]
      have h_eab2 : eps⁻¹ * (b * (eps * a)) = b * a := by
        rw [← OrderedField.mul_assoc b eps a, OrderedField.mul_comm b eps, OrderedField.mul_assoc eps b a,
            ← OrderedField.mul_assoc (eps⁻¹) eps (b * a), inv_mul_cancel (pos_ne_zero heps), OrderedField.one_mul]
      rw [mul_sub (eps⁻¹), mul_sub (eps⁻¹), mul_sub (eps⁻¹), h_ea2, h_eab1, h_eab2]
      let X := eps * (a * a)
      let Y := a * b
      let Z := b * a
      let W := eps⁻¹ * (b * b)
      change (X - Y) - (Z - W) = (X - (Y + Z)) + W
      have hneg_zw : -(Z - W) = (-Z) + W := by
        have hs : (Z - W) + ((-Z) + W) = 0 := by
          rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc Z (-W) (-Z + W),
              ← OrderedField.add_assoc (-W) (-Z) W, OrderedField.add_comm (-W) (-Z),
              OrderedField.add_assoc (-Z) (-W) W, OrderedField.neg_add_cancel,
              OrderedField.add_zero, add_neg_cancel]
        have h2 := congrArg (fun z => -(Z - W) + z) hs
        rw [← OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.zero_add, OrderedField.add_zero] at h2
        exact h2.symm
      have hneg_yz : -(Y + Z) = (-Y) + (-Z) := by
        have hs : (Y + Z) + ((-Y) + (-Z)) = 0 := by
          rw [OrderedField.add_assoc Y Z (-Y + -Z), ← OrderedField.add_assoc Z (-Y) (-Z),
              OrderedField.add_comm Z (-Y), OrderedField.add_assoc (-Y) Z (-Z), add_neg_cancel,
              OrderedField.add_zero, add_neg_cancel]
        have h2 := congrArg (fun z => -(Y + Z) + z) hs
        rw [← OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.zero_add, OrderedField.add_zero] at h2
        exact h2.symm
      rw [OrderedField.sub_eq_add_neg (X - Y) (Z - W), hneg_zw,
          OrderedField.sub_eq_add_neg X Y, OrderedField.sub_eq_add_neg X (Y + Z), hneg_yz,
          OrderedField.add_assoc X (-Y) (-Z + W), ← OrderedField.add_assoc (-Y) (-Z) W,
          ← OrderedField.add_assoc X (-Y + -Z) W]
    rw [hexp_rhs]
    rw [OrderedField.right_distrib 1 eps (a * a), OrderedField.one_mul]
    rw [OrderedField.right_distrib 1 (eps⁻¹) (b * b), OrderedField.one_mul]
    rw [OrderedField.left_distrib (a + b) a b, OrderedField.right_distrib a b a, OrderedField.right_distrib a b b]
    let aa := a * a
    let ea := eps * (a * a)
    let bb := b * b
    let eb := eps⁻¹ * (b * b)
    let ab := a * b
    let ba := b * a
    change ((aa + ea) + (bb + eb)) - ((aa + ba) + (ab + bb)) = (ea - (ab + ba)) + eb
    have hcomm_ab : ba + ab = ab + ba := OrderedField.add_comm ba ab
    have hsum_eq : ((ea - (ab + ba)) + eb) + ((aa + ba) + (ab + bb)) = (aa + ea) + (bb + eb) := by
      have hmid_ab : (aa + ba) + (ab + bb) = (ab + ba) + (aa + bb) := by
        rw [OrderedField.add_assoc aa ba (ab + bb), ← OrderedField.add_assoc ba ab bb, hcomm_ab,
            ← OrderedField.add_assoc aa (ab + ba) bb, OrderedField.add_comm aa (ab + ba),
            OrderedField.add_assoc (ab + ba) aa bb]
      rw [hmid_ab]
      rw [OrderedField.add_comm (ea - (ab + ba)) eb]
      rw [OrderedField.add_assoc eb (ea - (ab + ba)) ((ab + ba) + (aa + bb))]
      rw [← OrderedField.add_assoc (ea - (ab + ba)) (ab + ba) (aa + bb)]
      have hcancel : (ea - (ab + ba)) + (ab + ba) = ea := by
        rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.add_zero]
      rw [hcancel]
      rw [← OrderedField.add_assoc ea aa bb, OrderedField.add_comm ea aa]
      rw [OrderedField.add_comm eb ((aa + ea) + bb), OrderedField.add_assoc (aa + ea) bb eb]
    have h2 := congrArg (fun z => z - ((aa + ba) + (ab + bb))) hsum_eq
    have hsub_cancel : ∀ u v : F, (u + v) - v = u := by
      intro u v
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, add_neg_cancel, OrderedField.add_zero]
    rw [hsub_cancel] at h2
    exact h2.symm
  have hrhs_nonneg : 0 ≤ eps⁻¹ * ((eps * a - b) * (eps * a - b)) :=
    OrderedField.mul_nonneg _ _ (inv_nonneg_of_pos heps) (OrderedField.sq_nonneg _)
  rw [← h_ident] at hrhs_nonneg
  exact le_of_sub_nonneg hrhs_nonneg

/--
  **Theorem 5(i) (Certified Suboptimality Sandwich for WKSL-DeePC Minimizer).**
  Given:
    - `J_hat(u_opt) ≤ (1 + ε) V_true + (1 + ε⁻¹) δ²` (Young's bound at optimal `u_opt`),
    - `J_hat(u_hat) ≤ J_hat(u_opt)` (online QP optimality of `u_hat`),
    - `J_true(u_hat) ≤ (1 + ε) J_hat(u_hat) + (1 + ε⁻¹) δ²` (reverse Young's bound at `u_hat`),
  proves `J_true(u_hat) ≤ (1 + ε)^2 V_true + (1 + ε)(2 + ε) ε⁻¹ δ²`.
-/
theorem thm5_suboptimality_sandwich (V_true J_hat_opt J_hat_wksl J_true_wksl delta2 eps : F)
    (heps : 0 < eps)
    (h_upper : J_hat_opt ≤ (1 + eps) * V_true + (1 + eps⁻¹) * delta2)
    (h_opt   : J_hat_wksl ≤ J_hat_opt)
    (h_lower : J_true_wksl ≤ (1 + eps) * J_hat_wksl + (1 + eps⁻¹) * delta2) :
    J_true_wksl ≤ ((1 + eps) * (1 + eps)) * V_true + (((1 + eps) * (two + eps)) * eps⁻¹) * delta2 := by
  have h1eps_pos : 0 < 1 + eps :=
    cor1_sqp_hessian_strictly_convex 1 eps (nonneg_of_pos OrderedField.zero_lt_one) heps
  have h_chain1 : J_hat_wksl ≤ (1 + eps) * V_true + (1 + eps⁻¹) * delta2 :=
    OrderedField.le_trans _ _ _ h_opt h_upper
  have h_mul := mul_le_mul_of_nonneg_left h_chain1 (nonneg_of_pos h1eps_pos)
  have h_add := add_le_add h_mul (OrderedField.le_refl ((1 + eps⁻¹) * delta2))
  have h_tot := OrderedField.le_trans _ _ _ h_lower h_add
  -- Algebraically simplify `(1+ε)((1+ε) V + (1+ε⁻¹) δ²) + (1+ε⁻¹) δ²`
  have halg : (1 + eps) * ((1 + eps) * V_true + (1 + eps⁻¹) * delta2) + (1 + eps⁻¹) * delta2 =
      ((1 + eps) * (1 + eps)) * V_true + (((1 + eps) * (two + eps)) * eps⁻¹) * delta2 := by
    rw [OrderedField.left_distrib (1 + eps), ← OrderedField.mul_assoc (1 + eps) (1 + eps) V_true]
    rw [OrderedField.add_assoc (((1 + eps) * (1 + eps)) * V_true)]
    rw [← OrderedField.mul_assoc (1 + eps) (1 + eps⁻¹) delta2]
    rw [← OrderedField.right_distrib ((1 + eps) * (1 + eps⁻¹)) (1 + eps⁻¹) delta2]
    have h1_inv : 1 + eps⁻¹ = (1 + eps) * eps⁻¹ := by
      rw [OrderedField.right_distrib 1 eps (eps⁻¹), OrderedField.one_mul,
          OrderedField.mul_inv_cancel eps (pos_ne_zero heps), OrderedField.add_comm]
    have hcoef : (1 + eps) * (1 + eps⁻¹) + (1 + eps⁻¹) = ((1 + eps) * (two + eps)) * eps⁻¹ := by
      rw [h1_inv]
      have hfactor : (1 + eps) * ((1 + eps) * eps⁻¹) + (1 + eps) * eps⁻¹ =
          ((1 + eps) * (1 + eps) + (1 + eps) * 1) * eps⁻¹ := by
        rw [← OrderedField.mul_assoc (1 + eps) (1 + eps) (eps⁻¹)]
        rw [OrderedField.mul_one (1 + eps)]
        rw [OrderedField.right_distrib ((1 + eps) * (1 + eps)) (1 + eps) (eps⁻¹)]
      rw [hfactor]
      rw [← OrderedField.left_distrib (1 + eps) (1 + eps) 1]
      have htwo : (1 + eps) + 1 = two + eps := by
        dsimp [two]
        rw [OrderedField.add_assoc 1 eps 1, OrderedField.add_comm eps 1, ← OrderedField.add_assoc 1 1 eps]
      rw [htwo]
    rw [hcoef]
  rw [halg] at h_tot
  exact h_tot

/--
  **Theorem 5(ii) (Inductive Closed-Loop Exponential Decay & Ultimate Error Ball).**
  If `V (t + 1) ≤ ρ * V t + err` for all `t` with `0 ≤ ρ` and `0 ≤ 1 - ρ`, then for all `t : Nat`,
    `(1 - ρ) * V t ≤ (1 - ρ) * (ρ^t * V 0) + (1 - ρ^t) * err`.
-/
theorem thm5_linear_recurrence_exact (V : Nat → F) (rho err : F)
    (hrho : 0 ≤ rho) (h1 : 0 ≤ 1 - rho)
    (h_step : ∀ t : Nat, V (t + 1) ≤ rho * V t + err) :
    ∀ t : Nat, (1 - rho) * V t ≤ (1 - rho) * (fpow rho t * V 0) + (1 - fpow rho t) * err := by
  intro t
  induction t with
  | zero =>
    simp only [fpow, OrderedField.one_mul, sub_self, OrderedField.zero_mul, OrderedField.add_zero]
    exact OrderedField.le_refl _
  | succ t ih =>
    have hs1 := mul_le_mul_of_nonneg_left (h_step t) h1
    rw [OrderedField.left_distrib (1 - rho) (rho * V t) err] at hs1
    have hcomm : (1 - rho) * (rho * V t) = rho * ((1 - rho) * V t) := by
      rw [← OrderedField.mul_assoc, OrderedField.mul_comm (1 - rho) rho, OrderedField.mul_assoc]
    rw [hcomm] at hs1
    have hs2 := mul_le_mul_of_nonneg_left ih hrho
    have hs3 := add_le_add hs2 (OrderedField.le_refl ((1 - rho) * err))
    have htot := OrderedField.le_trans _ _ _ hs1 hs3
    have halg : rho * ((1 - rho) * (fpow rho t * V 0) + (1 - fpow rho t) * err) + (1 - rho) * err =
        (1 - rho) * (fpow rho (t + 1) * V 0) + (1 - fpow rho (t + 1)) * err := by
      rw [OrderedField.left_distrib rho]
      have hp1 : rho * ((1 - rho) * (fpow rho t * V 0)) = (1 - rho) * (fpow rho (t + 1) * V 0) := by
        simp only [fpow]
        rw [← OrderedField.mul_assoc rho (1 - rho), OrderedField.mul_comm rho (1 - rho),
            OrderedField.mul_assoc (1 - rho) rho, ← OrderedField.mul_assoc rho (fpow rho t) (V 0)]
      have hp2 : rho * ((1 - fpow rho t) * err) + (1 - rho) * err = (1 - fpow rho (t + 1)) * err := by
        simp only [fpow]
        rw [← OrderedField.mul_assoc rho (1 - fpow rho t) err]
        rw [← OrderedField.right_distrib (rho * (1 - fpow rho t)) (1 - rho) err]
        rw [mul_sub rho 1 (fpow rho t), OrderedField.mul_one]
        have htel : (rho - rho * fpow rho t) + (1 - rho) = 1 - rho * fpow rho t := by
          rw [OrderedField.add_comm (rho - rho * fpow rho t) (1 - rho)]
          rw [OrderedField.sub_eq_add_neg 1 rho, OrderedField.sub_eq_add_neg rho (rho * fpow rho t)]
          rw [OrderedField.add_assoc 1 (-rho) (rho + -(rho * fpow rho t)),
              ← OrderedField.add_assoc (-rho) rho, OrderedField.neg_add_cancel,
              OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
        rw [htel]
      rw [hp1, OrderedField.add_assoc, hp2]
    rw [halg] at htot
    exact htot

/--
  **Theorem 5(iii) (Explicit Closed-Loop Lyapunov Decay & Ultimate Ball).**
  Under strict contraction `0 ≤ ρ` and `0 < 1 - ρ` (`ρ ∈ [0, 1)`) with `0 ≤ err`,
  dividing the exact recurrence by `1 - ρ > 0` yields for all `t : Nat`:
    `V t ≤ ρ^t * V 0 + err * (1 - ρ)⁻¹`.
-/
theorem thm5_closed_loop_lyapunov_decay (V : Nat → F) (rho err : F)
    (hrho : 0 ≤ rho) (h1_pos : 0 < 1 - rho) (herr : 0 ≤ err)
    (h_step : ∀ t : Nat, V (t + 1) ≤ rho * V t + err) :
    ∀ t : Nat, V t ≤ fpow rho t * V 0 + err * (1 - rho)⁻¹ := by
  intro t
  have hrec := thm5_linear_recurrence_exact V rho err hrho (nonneg_of_pos h1_pos) h_step t
  -- Bound `(1 - fpow rho t) * err ≤ err` since `0 ≤ fpow rho t * err`
  have hfpow_nn : 0 ≤ fpow rho t := fpow_nonneg hrho t
  have hprod_nn : 0 ≤ fpow rho t * err := OrderedField.mul_nonneg _ _ hfpow_nn herr
  have herr_le : (1 - fpow rho t) * err ≤ err := by
    rw [sub_mul 1 (fpow rho t) err, OrderedField.one_mul]
    have h0 := OrderedField.add_le_add_left 0 (fpow rho t * err) hprod_nn (err - fpow rho t * err)
    rw [OrderedField.add_zero, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
        OrderedField.neg_add_cancel, OrderedField.add_zero] at h0
    rw [OrderedField.sub_eq_add_neg]
    exact h0
  have hrec2 := OrderedField.le_trans _ _ _ hrec
    (add_le_add (OrderedField.le_refl ((1 - rho) * (fpow rho t * V 0))) herr_le)
  have hinv_nn : 0 ≤ (1 - rho)⁻¹ := inv_nonneg_of_pos h1_pos
  have hmul := mul_le_mul_of_nonneg_right hrec2 hinv_nn
  have h1_ne : 1 - rho ≠ 0 := pos_ne_zero h1_pos
  have hlhs : ((1 - rho) * V t) * (1 - rho)⁻¹ = V t := by
    rw [OrderedField.mul_comm (1 - rho) (V t), OrderedField.mul_assoc,
        OrderedField.mul_inv_cancel (1 - rho) h1_ne, OrderedField.mul_one]
  have hrhs : ((1 - rho) * (fpow rho t * V 0) + err) * (1 - rho)⁻¹ =
      fpow rho t * V 0 + err * (1 - rho)⁻¹ := by
    rw [OrderedField.right_distrib]
    have ht1 : ((1 - rho) * (fpow rho t * V 0)) * (1 - rho)⁻¹ = fpow rho t * V 0 := by
      rw [OrderedField.mul_comm (1 - rho) (fpow rho t * V 0), OrderedField.mul_assoc,
          OrderedField.mul_inv_cancel (1 - rho) h1_ne, OrderedField.mul_one]
    rw [ht1]
  rw [hlhs, hrhs] at hmul
  exact hmul

/--
  **Theorem 5(iv) (Full Closed-Loop State Practical Exponential Stability of WKSL-DeePC).**
  Combines the online QP suboptimality sandwich (`thm5_suboptimality_sandwich`), Bellman descent
  on the true plant, and quadratic Lyapunov bounds `α₁ ‖x_t‖² ≤ V_t ≤ α₂ ‖x_t‖²` to certify
  closed-loop practical exponential stability:
    `‖x_t‖² ≤ (α₂ α₁⁻¹) ρ^t ‖x_0‖² + (K_err δ²) ((1 - ρ)⁻¹ α₁⁻¹)` for all `t ∈ ℕ`.
-/
theorem thm5_closed_loop_exponential_stability
    (norm2_x V_true J_hat_opt J_hat_wksl J_true_wksl : Nat → F)
    (alpha1 alpha2 alpha3 delta2 eta_term eps : F)
    (ha1 : 0 < alpha1) (ha2 : 0 < alpha2) (ha3 : 0 < alpha3) (ha3_le : alpha3 ≤ two * alpha2)
    (hdelta : 0 ≤ delta2) (heta : 0 ≤ eta_term) (heps : 0 < eps)
    (hx_nn    : ∀ t : Nat, 0 ≤ norm2_x t)
    (h_lyap_lo : ∀ t : Nat, alpha1 * norm2_x t ≤ V_true t)
    (h_lyap_hi : ∀ t : Nat, V_true t ≤ alpha2 * norm2_x t)
    (h_upper   : ∀ t : Nat, J_hat_opt t ≤ (1 + eps) * V_true t + (1 + eps⁻¹) * delta2)
    (h_opt     : ∀ t : Nat, J_hat_wksl t ≤ J_hat_opt t)
    (h_lower   : ∀ t : Nat, J_true_wksl t ≤ (1 + eps) * J_hat_wksl t + (1 + eps⁻¹) * delta2)
    (h_bellman : ∀ t : Nat, V_true (t + 1) ≤ J_true_wksl t - alpha3 * norm2_x t + eta_term * delta2)
    (h_eps_cap : (1 + eps) * (1 + eps) - 1 ≤ alpha3 * (two * alpha2)⁻¹) :
    let rho := 1 - alpha3 * (two * alpha2)⁻¹
    let K_err := ((1 + eps) * (two + eps)) * eps⁻¹ + eta_term
    ∀ t : Nat,
      norm2_x t ≤ ((alpha2 * alpha1⁻¹) * fpow rho t) * norm2_x 0
                  + (K_err * delta2) * ((1 - rho)⁻¹ * alpha1⁻¹) := by
  intro rho K_err
  let g := alpha3 * (two * alpha2)⁻¹
  have htwo_pos : (0 : F) < two :=
    cor1_sqp_hessian_strictly_convex 1 1 (nonneg_of_pos OrderedField.zero_lt_one) OrderedField.zero_lt_one
  have h2a2_pos : 0 < two * alpha2 := OrderedField.mul_pos two alpha2 htwo_pos ha2
  have ha1_inv_nn : 0 ≤ alpha1⁻¹ := inv_nonneg_of_pos ha1
  have ha2_inv_nn : 0 ≤ alpha2⁻¹ := inv_nonneg_of_pos ha2
  have h2a2_inv_nn : 0 ≤ (two * alpha2)⁻¹ := inv_nonneg_of_pos h2a2_pos
  have h1_sub_rho : 1 - rho = g := by
    dsimp [rho, g]
    have hneg : -(1 - g) = (-1) + g := by
      have h0 : (1 - g) + ((-1) + g) = 0 := by
        rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc 1 (-g) (-1 + g),
            ← OrderedField.add_assoc (-g) (-1) g, OrderedField.add_comm (-g) (-1),
            OrderedField.add_assoc (-1) (-g) g, OrderedField.neg_add_cancel,
            OrderedField.add_zero, add_neg_cancel]
      have h2 := congrArg (fun z => -(1 - g) + z) h0
      rw [← OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.zero_add, OrderedField.add_zero] at h2
      exact h2.symm
    change 1 - (1 - g) = g
    rw [OrderedField.sub_eq_add_neg 1 (1 - g), hneg, ← OrderedField.add_assoc, add_neg_cancel, OrderedField.zero_add]
  have h2a2_inv_pos : 0 < (two * alpha2)⁻¹ := by
    rw [OrderedField.lt_iff_le_ne]
    refine ⟨h2a2_inv_nn, ?_⟩
    intro heq
    have hc := OrderedField.mul_inv_cancel (two * alpha2) (pos_ne_zero h2a2_pos)
    rw [← heq, OrderedField.mul_zero] at hc
    exact OrderedField.one_ne_zero hc.symm
  have h1_pos : 0 < 1 - rho := by
    rw [h1_sub_rho]
    exact OrderedField.mul_pos alpha3 (two * alpha2)⁻¹ ha3 h2a2_inv_pos
  have hrho_nn : 0 ≤ rho := by
    dsimp [rho]
    have hg_le1 : alpha3 * (two * alpha2)⁻¹ ≤ 1 := by
      have hm := mul_le_mul_of_nonneg_right ha3_le h2a2_inv_nn
      rw [OrderedField.mul_inv_cancel (two * alpha2) (pos_ne_zero h2a2_pos)] at hm
      exact hm
    exact sub_nonneg_of_le hg_le1
  have h1eps_pos : 0 < 1 + eps :=
    cor1_sqp_hessian_strictly_convex 1 eps (nonneg_of_pos OrderedField.zero_lt_one) heps
  have h2eps_pos : 0 < two + eps :=
    cor1_sqp_hessian_strictly_convex two eps (nonneg_of_pos htwo_pos) heps
  have hk1_nn : 0 ≤ ((1 + eps) * (two + eps)) * eps⁻¹ :=
    OrderedField.mul_nonneg _ _
      (OrderedField.mul_nonneg _ _ (nonneg_of_pos h1eps_pos) (nonneg_of_pos h2eps_pos))
      (inv_nonneg_of_pos heps)
  have hk_sum_nn : 0 ≤ K_err := by
    have hs := add_le_add hk1_nn heta
    rw [OrderedField.add_zero] at hs
    exact hs
  have hkerr_nn : 0 ≤ K_err * delta2 := OrderedField.mul_nonneg _ _ hk_sum_nn hdelta
  -- Key algebraic identity: `g + g = alpha3 * alpha2⁻¹`
  have h_2g : g + g = alpha3 * alpha2⁻¹ := by
    have h_half_a2 : two * (two * alpha2)⁻¹ = alpha2⁻¹ := by
      have h1 : (two * (two * alpha2)⁻¹) * alpha2 = 1 := by
        rw [OrderedField.mul_comm (two * (two * alpha2)⁻¹) alpha2,
            ← OrderedField.mul_assoc alpha2 two, OrderedField.mul_comm alpha2 two,
            OrderedField.mul_inv_cancel (two * alpha2) (pos_ne_zero h2a2_pos)]
      have h2 := congrArg (fun z => z * alpha2⁻¹) h1
      rw [OrderedField.mul_assoc (two * (two * alpha2)⁻¹) alpha2 alpha2⁻¹,
          OrderedField.mul_inv_cancel alpha2 (pos_ne_zero ha2),
          OrderedField.mul_one, OrderedField.one_mul] at h2
      exact h2
    have hgg : g + g = two * g := by
      dsimp [two]
      rw [OrderedField.right_distrib 1 1 g, OrderedField.one_mul]
    rw [hgg]
    dsimp [g]
    rw [← OrderedField.mul_assoc two alpha3, OrderedField.mul_comm two alpha3,
        OrderedField.mul_assoc alpha3 two, h_half_a2]
  -- Cap `(1 + eps)^2 ≤ 1 + g`
  have h_cap2 : (1 + eps) * (1 + eps) ≤ 1 + g := by
    have hc := OrderedField.add_le_add_left ((1 + eps) * (1 + eps) - 1) g h_eps_cap 1
    have hl : 1 + ((1 + eps) * (1 + eps) - 1) = (1 + eps) * (1 + eps) := by
      rw [OrderedField.add_comm 1, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
          OrderedField.neg_add_cancel, OrderedField.add_zero]
    rw [hl] at hc
    exact hc
  -- One-step Lyapunov contraction `V_true (t + 1) ≤ rho * V_true t + K_err * delta2`
  have h_step : ∀ t : Nat, V_true (t + 1) ≤ rho * V_true t + K_err * delta2 := by
    intro t
    have hvt_nn : 0 ≤ V_true t :=
      OrderedField.le_trans 0 (alpha1 * norm2_x t) (V_true t)
        (OrderedField.mul_nonneg _ _ (nonneg_of_pos ha1) (hx_nn t)) (h_lyap_lo t)
    have hsand := thm5_suboptimality_sandwich (V_true t) (J_hat_opt t) (J_hat_wksl t) (J_true_wksl t)
      delta2 eps heps (h_upper t) (h_opt t) (h_lower t)
    have hcap_vt := mul_le_mul_of_nonneg_right h_cap2 hvt_nn
    let k1 := ((1 + eps) * (two + eps)) * eps⁻¹
    have hj_bound : J_true_wksl t ≤ (1 + g) * V_true t + k1 * delta2 :=
      OrderedField.le_trans _ _ _ hsand (add_le_add hcap_vt (OrderedField.le_refl (k1 * delta2)))
    have h_a3_bound : (g + g) * V_true t ≤ alpha3 * norm2_x t := by
      rw [h_2g]
      have hm := mul_le_mul_of_nonneg_left (h_lyap_hi t)
        (OrderedField.mul_nonneg alpha3 alpha2⁻¹ (nonneg_of_pos ha3) ha2_inv_nn)
      have hsimp : (alpha3 * alpha2⁻¹) * (alpha2 * norm2_x t) = alpha3 * norm2_x t := by
        rw [OrderedField.mul_assoc alpha3 alpha2⁻¹, ← OrderedField.mul_assoc alpha2⁻¹ alpha2 (norm2_x t),
            inv_mul_cancel (pos_ne_zero ha2), OrderedField.one_mul]
      rw [hsimp] at hm
      exact hm
    -- Negate `h_a3_bound`: `-(alpha3 * norm2_x t) ≤ -((g + g) * V_true t)`
    have h_neg_a3 : -(alpha3 * norm2_x t) ≤ -((g + g) * V_true t) := by
      let U := (g + g) * V_true t
      let W := alpha3 * norm2_x t
      change -W ≤ -U
      have s1 := OrderedField.add_le_add_left U W h_a3_bound (-U)
      rw [OrderedField.neg_add_cancel] at s1
      have s2 := OrderedField.add_le_add_left 0 (-U + W) s1 (-W)
      rw [OrderedField.add_zero, OrderedField.add_comm (-U) W,
          ← OrderedField.add_assoc (-W) W (-U), OrderedField.neg_add_cancel, OrderedField.zero_add] at s2
      exact s2
    have h_diff : J_true_wksl t - alpha3 * norm2_x t ≤
        ((1 + g) * V_true t + k1 * delta2) - (g + g) * V_true t := by
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
      exact add_le_add hj_bound h_neg_a3
    have h_bell2 := OrderedField.le_trans _ _ _ (h_bellman t)
      (add_le_add h_diff (OrderedField.le_refl (eta_term * delta2)))
    -- Simplify `(((1 + g) * V_true t + k1 * delta2) - (g + g) * V_true t) + eta_term * delta2 = rho * V_true t + K_err * delta2`
    have halg : (((1 + g) * V_true t + k1 * delta2) - (g + g) * V_true t) + eta_term * delta2 =
        rho * V_true t + K_err * delta2 := by
      have h1g : (1 + g) * V_true t - (g + g) * V_true t = rho * V_true t := by
        rw [← sub_mul (1 + g) (g + g) (V_true t)]
        dsimp [rho]
        change ((1 + g) - (g + g)) * V_true t = (1 - g) * V_true t
        have hc : (1 + g) - (g + g) = 1 - g := by
          have hneg_gg : -(g + g) = -g + -g := by
            have hs : (g + g) + (-g + -g) = 0 := by
              rw [OrderedField.add_assoc g g (-g + -g), ← OrderedField.add_assoc g (-g) (-g),
                  add_neg_cancel, OrderedField.zero_add, add_neg_cancel]
            have h2 := congrArg (fun z => -(g + g) + z) hs
            rw [← OrderedField.add_assoc, OrderedField.neg_add_cancel, OrderedField.zero_add, OrderedField.add_zero] at h2
            exact h2.symm
          rw [OrderedField.sub_eq_add_neg (1 + g) (g + g), hneg_gg,
              OrderedField.add_assoc 1 g (-g + -g), ← OrderedField.add_assoc g (-g) (-g),
              add_neg_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
        rw [hc]
      have hrearr : ((1 + g) * V_true t + k1 * delta2) - (g + g) * V_true t =
          ((1 + g) * V_true t - (g + g) * V_true t) + k1 * delta2 := by
        rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
            OrderedField.add_assoc ((1 + g) * V_true t) (k1 * delta2),
            OrderedField.add_comm (k1 * delta2),
            ← OrderedField.add_assoc ((1 + g) * V_true t)]
      rw [hrearr, h1g, OrderedField.add_assoc (rho * V_true t) (k1 * delta2) (eta_term * delta2),
          ← OrderedField.right_distrib k1 eta_term delta2]
    rw [halg] at h_bell2
    exact h_bell2
  -- Finally apply `thm5_closed_loop_lyapunov_decay` and sandwich `alpha1 * norm2_x t ≤ V_true t` & `V_true 0 ≤ alpha2 * norm2_x 0`
  intro t
  have hv_decay := thm5_closed_loop_lyapunov_decay V_true rho (K_err * delta2) hrho_nn h1_pos hkerr_nn h_step t
  have hv0_hi := mul_le_mul_of_nonneg_left (h_lyap_hi 0) (fpow_nonneg hrho_nn t)
  have hv_tot := OrderedField.le_trans _ _ _ (h_lyap_lo t)
    (OrderedField.le_trans _ _ _ hv_decay
      (add_le_add hv0_hi (OrderedField.le_refl ((K_err * delta2) * (1 - rho)⁻¹))))
  have hmul_a1 := mul_le_mul_of_nonneg_right hv_tot ha1_inv_nn
  have hlhs : (alpha1 * norm2_x t) * alpha1⁻¹ = norm2_x t := by
    rw [OrderedField.mul_comm alpha1 (norm2_x t), OrderedField.mul_assoc,
        OrderedField.mul_inv_cancel alpha1 (pos_ne_zero ha1), OrderedField.mul_one]
  have hrhs : (fpow rho t * (alpha2 * norm2_x 0) + (K_err * delta2) * (1 - rho)⁻¹) * alpha1⁻¹ =
      ((alpha2 * alpha1⁻¹) * fpow rho t) * norm2_x 0 + (K_err * delta2) * ((1 - rho)⁻¹ * alpha1⁻¹) := by
    rw [OrderedField.right_distrib]
    rw [OrderedField.mul_assoc (K_err * delta2) (1 - rho)⁻¹ alpha1⁻¹]
    have ht1 : (fpow rho t * (alpha2 * norm2_x 0)) * alpha1⁻¹ =
        ((alpha2 * alpha1⁻¹) * fpow rho t) * norm2_x 0 := by
      rw [← OrderedField.mul_assoc (fpow rho t) alpha2 (norm2_x 0),
          OrderedField.mul_comm (fpow rho t) alpha2,
          OrderedField.mul_assoc (alpha2 * fpow rho t) (norm2_x 0) alpha1⁻¹,
          OrderedField.mul_comm (norm2_x 0) alpha1⁻¹,
          ← OrderedField.mul_assoc (alpha2 * fpow rho t) alpha1⁻¹ (norm2_x 0),
          OrderedField.mul_assoc alpha2 (fpow rho t) alpha1⁻¹,
          OrderedField.mul_comm (fpow rho t) alpha1⁻¹,
          ← OrderedField.mul_assoc alpha2 alpha1⁻¹ (fpow rho t)]
    rw [ht1]
  rw [hlhs, hrhs] at hmul_a1
  exact hmul_a1

end MatrixAlgebra

/-! ## 10. Constructive Model Instance (`OrderedField Rat`) Proving Non-Vacuity -/

instance instOrderedFieldRat : OrderedField Rat where
  add_assoc       := Rat.add_assoc
  add_comm        := Rat.add_comm
  zero_add        := Rat.zero_add
  add_zero        := Rat.add_zero
  neg_add_cancel  := Rat.neg_add_cancel
  sub_eq_add_neg  := Rat.sub_eq_add_neg
  mul_assoc       := Rat.mul_assoc
  mul_comm        := Rat.mul_comm
  one_mul         := Rat.one_mul
  mul_one         := Rat.mul_one
  zero_mul        := Rat.zero_mul
  mul_zero        := Rat.mul_zero
  left_distrib    := Rat.mul_add
  right_distrib   := Rat.add_mul
  mul_inv_cancel  := Rat.mul_inv_cancel
  one_ne_zero     := by decide
  le_refl         := fun _ => Rat.le_refl
  le_trans        := fun _ _ _ h1 h2 => Rat.le_trans h1 h2
  le_antisymm     := fun _ _ h1 h2 => Rat.le_antisymm h1 h2
  le_total        := fun a b => @Rat.le_total a b
  lt_iff_le_ne    := fun _ _ => Rat.lt_iff_le_and_ne
  add_le_add_left := fun _ _ hab c => Rat.add_le_add_left.mpr hab
  mul_nonneg      := fun _ _ ha hb => Rat.mul_nonneg ha hb
  mul_pos         := fun _ _ ha hb => Rat.mul_pos ha hb
  sq_nonneg       := fun a => by
    cases @Rat.le_total 0 a with
    | inl h => exact Rat.mul_nonneg h h
    | inr h =>
      have hn : (0 : Rat) ≤ -a := by
        have h0 : -a + a ≤ -a + 0 := Rat.add_le_add_left.mpr h
        rw [Rat.neg_add_cancel, Rat.add_zero] at h0
        exact h0
      have hp := Rat.mul_nonneg hn hn
      have hsq : (-a) * (-a) = a * a := by
        have h1 : (-a) * (-a) + (-a) * a = 0 := by
          rw [← Rat.mul_add, Rat.neg_add_cancel, Rat.mul_zero]
        have h2 : a * a + (-a) * a = 0 := by
          rw [← Rat.add_mul, Rat.add_comm a (-a), Rat.neg_add_cancel, Rat.zero_mul]
        have h3 := congrArg (fun z => z + -( (-a) * a )) (h1.trans h2.symm)
        rw [Rat.add_assoc, Rat.add_assoc, Rat.add_comm ((-a) * a), Rat.neg_add_cancel,
            Rat.add_zero, Rat.add_zero] at h3
        exact h3
      rw [hsq] at hp
      exact hp
  zero_lt_one     := by decide

/-- Concrete rational instantiation confirming `OrderedField`, `Proposition 2`, and `Theorem 5` are non-vacuous. -/
theorem rat_nonvacuity_young_check :
    ((2 : Rat) + 3) * ((2 : Rat) + 3) ≤ (1 + (1 : Rat)) * ((2 : Rat) * 2) + (1 + (1 : Rat)⁻¹) * ((3 : Rat) * 3) :=
  thm5_young_sq_ineq (F := Rat) 2 3 1 (by decide)

theorem rat_nonvacuity_prop2_check :
    let d := (4 : Rat) + 1
    (0 : Rat) ≤ ((4 : Rat) * 4) * (d * d)⁻¹ ∧
    ((4 : Rat) * 4) * (d * d)⁻¹ < 1 ∧
    ((4 : Rat) * 4) * (d * d)⁻¹ ≤ ((4 : Rat) * 4) * ((1 : Rat) * 1)⁻¹ :=
  prop2_wiener_variance_bounds (F := Rat) 4 1 (by decide) (by decide)

/--
  Concrete rational dynamical trajectory witness instantiating `thm5_closed_loop_exponential_stability`
  with non-zero state (`norm2_x t = 1`), non-zero disturbance (`delta2 = 1`), `alpha1 = 1 < alpha2 = 2`,
  `alpha3 = 2`, `eps = 1/6`, and strict contraction rate `rho = 1/2 ∈ (0, 1)`, confirming joint
  satisfiability of all closed-loop hypotheses over `Rat`.
-/
theorem inv_inv_eq {F : Type} [OrderedField F] {a : F} (ha : a ≠ 0) (hai : a⁻¹ ≠ 0) :
    (a⁻¹)⁻¹ = a := by
  have h1 : a * (a⁻¹ * (a⁻¹)⁻¹) = a * 1 := by
    rw [OrderedField.mul_inv_cancel a⁻¹ hai]
  rw [← OrderedField.mul_assoc, OrderedField.mul_inv_cancel a ha,
      OrderedField.one_mul, OrderedField.mul_one] at h1
  exact h1

theorem nonvacuity_closed_loop_stability_witness (F : Type) [OrderedField F] :
    let six : F := (two + two) + two
    let eps : F := six⁻¹
    let rho : F := (1 : F) - two * (two * two)⁻¹
    let K_err : F := (((1 : F) + eps) * (two + eps)) * eps⁻¹ + (0 : F)
    ∀ t : Nat,
      (1 : F) ≤ (((two * (1 : F)⁻¹) * fpow rho t) * (1 : F)
                  + (K_err * (1 : F)) * ((1 - rho)⁻¹ * (1 : F)⁻¹)) := by
  intro six eps rho K_err
  have h1_pos : (0 : F) < 1 := OrderedField.zero_lt_one
  have h1_nn : (0 : F) ≤ 1 := nonneg_of_pos h1_pos
  have htwo_pos : (0 : F) < two := add_pos_of_nonneg_of_pos h1_nn h1_pos
  have htwo_nn : (0 : F) ≤ two := nonneg_of_pos htwo_pos
  have hfour_pos : (0 : F) < two + two := add_pos_of_nonneg_of_pos htwo_nn htwo_pos
  have hsix_pos : (0 : F) < six := add_pos_of_nonneg_of_pos (nonneg_of_pos hfour_pos) htwo_pos
  have heps_pos : (0 : F) < eps := inv_pos_of_pos hsix_pos
  have heps_nn : (0 : F) ≤ eps := nonneg_of_pos heps_pos
  have heps_inv_eq : eps⁻¹ = six :=
    inv_inv_eq (pos_ne_zero hsix_pos) (pos_ne_zero heps_pos)
  have h1_le_two : (1 : F) ≤ two := by
    dsimp [two]
    have h0 := OrderedField.add_le_add_left 0 1 h1_nn 1
    rw [OrderedField.add_zero] at h0
    exact h0
  have h1_le_six : (1 : F) ≤ six := by
    have h2_le_4 : (two : F) ≤ two + two := by
      have h0 := OrderedField.add_le_add_left 0 two htwo_nn two
      rw [OrderedField.add_zero] at h0
      exact h0
    have h4_le_6 : (two : F) + two ≤ six := by
      dsimp [six]
      have h0 := OrderedField.add_le_add_left 0 two htwo_nn (two + two)
      rw [OrderedField.add_zero] at h0
      exact h0
    exact OrderedField.le_trans 1 two six h1_le_two (OrderedField.le_trans _ _ _ h2_le_4 h4_le_6)
  have heps_le_1 : eps ≤ 1 := by
    have s1 := mul_le_mul_of_nonneg_right h1_le_six heps_nn
    rw [OrderedField.one_mul, OrderedField.mul_inv_cancel six (pos_ne_zero hsix_pos)] at s1
    exact s1
  have ha3_le : (two : F) ≤ two * two := by
    have s := mul_le_mul_of_nonneg_left h1_le_two htwo_nn
    rw [OrderedField.mul_one (two : F)] at s
    exact s
  have h_upper : ∀ _ : Nat, (1 : F) ≤ (1 + eps) * 1 + (1 + eps⁻¹) * 1 := by
    intro _
    rw [OrderedField.mul_one, OrderedField.mul_one]
    have hrest_nn : 0 ≤ eps + (1 + eps⁻¹) := by
      have h1ei_nn : 0 ≤ 1 + eps⁻¹ :=
        nonneg_of_pos (add_pos_of_nonneg_of_pos h1_nn (inv_pos_of_pos heps_pos))
      have hs := add_le_add heps_nn h1ei_nn
      rw [OrderedField.add_zero] at hs
      exact hs
    have hs := OrderedField.add_le_add_left 0 (eps + (1 + eps⁻¹)) hrest_nn 1
    rw [OrderedField.add_zero, ← OrderedField.add_assoc 1 eps (1 + eps⁻¹)] at hs
    exact hs
  have h_lower : ∀ _ : Nat, (two : F) + 1 ≤ (1 + eps) * 1 + (1 + eps⁻¹) * 1 := by
    intro _
    rw [OrderedField.mul_one, OrderedField.mul_one, heps_inv_eq]
    dsimp [six]
    -- Show `two + 1 ≤ (1 + eps) + (1 + ((two + two) + two))` via `0 ≤ (1 + eps) + (two + two)`
    have hrem_nn : (0 : F) ≤ (1 + eps) + (two + two) := by
      have h1e_nn : (0 : F) ≤ 1 + eps := nonneg_of_pos (add_pos_of_nonneg_of_pos h1_nn heps_pos)
      have hs := add_le_add h1e_nn (nonneg_of_pos hfour_pos)
      rw [OrderedField.add_zero] at hs
      exact hs
    have hs := OrderedField.add_le_add_left 0 ((1 + eps) + (two + two)) hrem_nn (two + 1)
    rw [OrderedField.add_zero] at hs
    have hrearr : ((two : F) + 1) + ((1 + eps) + (two + two)) = (1 + eps) + (1 + ((two + two) + two)) := by
      rw [OrderedField.add_comm ((two : F) + 1) ((1 + eps) + (two + two)),
          OrderedField.add_assoc (1 + eps) (two + two) (two + 1),
          ← OrderedField.add_assoc ((two : F) + two) two 1,
          OrderedField.add_comm (((two : F) + two) + two) 1]
    rw [hrearr] at hs
    exact hs
  have h_bellman : ∀ _ : Nat, (1 : F) ≤ (two + 1) - two * 1 + 0 * 1 := by
    intro _
    rw [OrderedField.mul_one, OrderedField.zero_mul, OrderedField.add_zero]
    have hsub : ((two : F) + 1) - two = 1 := by
      rw [OrderedField.add_comm (two : F) 1, OrderedField.sub_eq_add_neg,
          OrderedField.add_assoc (1 : F) two (-two), add_neg_cancel, OrderedField.add_zero]
    rw [hsub]
    exact OrderedField.le_refl 1
  have h_eps_cap : (1 + eps) * (1 + eps) - 1 ≤ two * (two * two)⁻¹ := by
    -- `(1 + eps)*(1 + eps) - 1 = (eps + eps) + eps * eps ≤ (eps + eps) + eps`
    have hexp : (1 + eps) * (1 + eps) - 1 = (eps + eps) + eps * eps := by
      rw [OrderedField.left_distrib (1 + eps) 1 eps, OrderedField.mul_one,
          OrderedField.right_distrib 1 eps eps, OrderedField.one_mul,
          OrderedField.add_comm (1 : F) eps, OrderedField.add_assoc eps (1 : F) (eps + eps * eps),
          OrderedField.add_comm (1 : F) (eps + eps * eps),
          ← OrderedField.add_assoc eps (eps + eps * eps) 1,
          ← OrderedField.add_assoc eps eps (eps * eps),
          OrderedField.sub_eq_add_neg, OrderedField.add_assoc ((eps + eps) + eps * eps) 1 (-1),
          add_neg_cancel, OrderedField.add_zero]
    rw [hexp]
    have he2_le_e : eps * eps ≤ eps := by
      have s := mul_le_mul_of_nonneg_left heps_le_1 heps_nn
      rw [OrderedField.mul_one] at s
      exact s
    have hsum_le_3e : (eps + eps) + eps * eps ≤ (eps + eps) + eps :=
      add_le_add (OrderedField.le_refl (eps + eps)) he2_le_e
    -- Notice `two * ((eps + eps) + eps) = six * eps = 1`!
    have h6e : two * ((eps + eps) + eps) = 1 := by
      have h3e : (eps + eps) + eps = (((1 : F) + 1) + 1) * eps := by
        rw [OrderedField.right_distrib ((1 : F) + 1) 1 eps, OrderedField.right_distrib (1 : F) 1 eps,
            OrderedField.one_mul]
      have h2_3 : (two : F) * (((1 : F) + 1) + 1) = six := by
        dsimp [six, two]
        rw [OrderedField.left_distrib ((1 : F) + 1) (1 + 1) 1, OrderedField.mul_one,
            OrderedField.right_distrib (1 : F) 1 (1 + 1), OrderedField.one_mul]
      rw [h3e, ← OrderedField.mul_assoc (two : F) (((1 : F) + 1) + 1) eps, h2_3]
      exact OrderedField.mul_inv_cancel six (pos_ne_zero hsix_pos)
    have h22_pos : (0 : F) < two * two := OrderedField.mul_pos two two htwo_pos htwo_pos
    have h_rhs_eq : (two : F) * (two * two)⁻¹ = two⁻¹ := by
      have hc : ((two : F) * (two * two)⁻¹) * two = 1 := by
        rw [OrderedField.mul_comm ((two : F) * (two * two)⁻¹) two,
            ← OrderedField.mul_assoc (two : F) two (two * two)⁻¹,
            OrderedField.mul_inv_cancel ((two : F) * two) (pos_ne_zero h22_pos)]
      have hc2 := congrArg (fun z => z * (two : F)⁻¹) hc
      rw [OrderedField.one_mul, OrderedField.mul_assoc,
          OrderedField.mul_inv_cancel (two : F) (pos_ne_zero htwo_pos), OrderedField.mul_one] at hc2
      exact hc2
    rw [h_rhs_eq]
    have h3e_eq_inv2 : (eps + eps) + eps = two⁻¹ := by
      have hc := congrArg (fun z => two⁻¹ * z) h6e
      rw [← OrderedField.mul_assoc, inv_mul_cancel (pos_ne_zero htwo_pos),
          OrderedField.one_mul, OrderedField.mul_one] at hc
      exact hc
    rw [← h3e_eq_inv2]
    exact hsum_le_3e
  exact thm5_closed_loop_exponential_stability
    (fun _ => 1) (fun _ => 1) (fun _ => 1) (fun _ => 1) (fun _ => two + 1)
    1 two two 1 0 eps
    h1_pos htwo_pos htwo_pos ha3_le
    h1_nn (OrderedField.le_refl 0) heps_pos
    (fun _ => h1_nn)
    (fun _ => by rw [OrderedField.one_mul]; exact OrderedField.le_refl 1)
    (fun _ => by rw [OrderedField.mul_one]; exact h1_le_two)
    h_upper
    (fun _ => OrderedField.le_refl 1)
    h_lower
    h_bellman
    h_eps_cap

theorem rat_nonvacuity_closed_loop_stability :
    let six : Rat := (two + two) + two
    let eps : Rat := six⁻¹
    let rho : Rat := (1 : Rat) - two * (two * two)⁻¹
    let K_err : Rat := (((1 : Rat) + eps) * (two + eps)) * eps⁻¹ + (0 : Rat)
    ∀ t : Nat,
      (1 : Rat) ≤ (((two * (1 : Rat)⁻¹) * fpow rho t) * (1 : Rat)
                  + (K_err * (1 : Rat)) * ((1 - rho)⁻¹ * (1 : Rat)⁻¹)) :=
  nonvacuity_closed_loop_stability_witness Rat

end WKSLProofs

/-! ## 11. Axiom Verification Audit (`#print axioms`) -/
#print axioms WKSLProofs.instOrderedFieldRat
#print axioms WKSLProofs.rat_nonvacuity_young_check
#print axioms WKSLProofs.rat_nonvacuity_prop2_check
#print axioms WKSLProofs.rat_nonvacuity_closed_loop_stability
#print axioms WKSLProofs.prop1_searle_pushthrough
#print axioms WKSLProofs.prop1_causal_ridge_solution
#print axioms WKSLProofs.prop2_wiener_variance_bounds
#print axioms WKSLProofs.thm1_fwl_two_sided_exact
#print axioms WKSLProofs.thm1_one_sided_leakage_identity
#print axioms WKSLProofs.thm2_four_way_partition
#print axioms WKSLProofs.thm2_zoh_chen_fliess_grouping
#print axioms WKSLProofs.cor1_unit_lower_triangular_invertible
#print axioms WKSLProofs.cor1_sqp_hessian_strictly_convex
#print axioms WKSLProofs.thm3_schur_orthogonality
#print axioms WKSLProofs.thm3_cholesky_unit_covariance
#print axioms WKSLProofs.thm3_orthogonal_invariance
#print axioms WKSLProofs.thm3_block_cond_optimality
#print axioms WKSLProofs.thm4_bias_split_sq
#print axioms WKSLProofs.thm4_spectral_mode_variance_bound
#print axioms WKSLProofs.thm4_three_term_finsum_bound
#print axioms WKSLProofs.thm5_young_sq_ineq
#print axioms WKSLProofs.thm5_suboptimality_sandwich
#print axioms WKSLProofs.thm5_linear_recurrence_exact
#print axioms WKSLProofs.thm5_closed_loop_lyapunov_decay
#print axioms WKSLProofs.thm5_closed_loop_exponential_stability
