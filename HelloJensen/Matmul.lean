module

public import Mathlib.Algebra.Order.Ring.Abs
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Tactic.NormNum

@[expose] public section

namespace HelloJensen.Matmul

/-- Flat storage of exactly `n * n` mathematical integers. This models only the
integer-valued fixtures, not arbitrary Go `float32` matrices. -/
abbrev Matrix (n : Nat) := Fin (n * n) → Int

/-- Row-major offset, independently of any launch geometry or kernel. -/
def offset (n i j : Nat) : Nat := i * n + j

theorem offset_lt {n i j : Nat} (hi : i < n) (hj : j < n) :
    offset n i j < n * n := by
  calc
    i * n + j < i * n + n := Nat.add_lt_add_left hj _
    _ = (i + 1) * n := by rw [Nat.add_mul, Nat.one_mul]
    _ ≤ n * n := Nat.mul_le_mul_right n hi

/-- A coordinate read is always inside the flat storage, including for `n = 0`
(where no coordinate exists). -/
def entry {n : Nat} (a : Matrix n) (i j : Fin n) : Int :=
  a ⟨offset n i.val j.val, offset_lt i.isLt j.isLt⟩

/-- The fixture assumption on actual stored entries. -/
def Fixture {n : Nat} (a : Matrix n) : Prop := ∀ p, |a p| ≤ 3

/-- Sum any selected terms of the reference dot product. A sequential prefix is
obtained by selecting those `k` with `k.val < m`. -/
def partialDot {n : Nat} (a b : Matrix n) (i j : Fin n)
    (s : Finset (Fin n)) : Int :=
  ∑ k ∈ s, entry a i k * entry b k j

/-- The mathematical reference is `sum_k A[i*n+k] * B[k*n+j]`. -/
def dot {n : Nat} (a b : Matrix n) (i j : Fin n) : Int :=
  partialDot a b i j Finset.univ

/-- Square row-major multiplication, with the same flat-storage representation. -/
def matmul {n : Nat} (a b : Matrix n) : Matrix n := fun p =>
  if h : 0 < n then
    dot a b ⟨p.val / n, (Nat.div_lt_iff_lt_mul h).2 p.isLt⟩
      ⟨p.val % n, Nat.mod_lt _ h⟩
  else 0

/-- Reading the output at `(i,j)` gives precisely the reference dot. -/
theorem entry_matmul {n : Nat} (a b : Matrix n) (i j : Fin n) :
    entry (matmul a b) i j = dot a b i j := by
  have hn : 0 < n := Nat.zero_lt_of_lt i.isLt
  have hd : (i.val * n + j.val) / n = i.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt j.isLt]
    exact Nat.zero_add _
  simp only [entry, matmul, dite_eq_left hn, offset]
  congr 1 <;> apply Fin.ext
  · exact hd
  · exact (Nat.mul_add_mod_self_right _ _ _).trans (Nat.mod_eq_of_lt j.isLt)

theorem product_bound {n : Nat} {a b : Matrix n}
    (ha : Fixture a) (hb : Fixture b) (i j k : Fin n) :
    |entry a i k * entry b k j| ≤ 9 := by
  rw [abs_mul]
  change |entry a i k| * |entry b k j| ≤ (3 : Int) * 3
  exact mul_le_mul (ha _) (hb _) (abs_nonneg _) (by decide)

/-- Bounds the actual selected reference sum, not an assumed result. -/
theorem partialDot_bound {n : Nat} {a b : Matrix n}
    (ha : Fixture a) (hb : Fixture b) (i j : Fin n) (s : Finset (Fin n)) :
    |partialDot a b i j s| ≤ 9 * (s.card : Int) := by
  unfold partialDot
  calc
    _ ≤ ∑ k ∈ s, |entry a i k * entry b k j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _k ∈ s, (9 : Int) := Finset.sum_le_sum (fun k _ => product_bound ha hb i j k)
    _ = 9 * (s.card : Int) := by simp [mul_comm]

theorem dot_bound {n : Nat} {a b : Matrix n}
    (ha : Fixture a) (hb : Fixture b) (i j : Fin n) :
    |dot a b i j| ≤ 9 * (n : Int) := by
  simpa [dot] using partialDot_bound ha hb i j Finset.univ

/-- At fixture sizes, every selected partial sum lies well inside the consecutive
integer range of binary32. This is an integer inequality, not an IEEE semantics
or Go/kernel correspondence theorem. Products are separately bounded by 9. -/
theorem partialDot_binary32_range {n : Nat} {a b : Matrix n}
    (hn : n ≤ 2048) (ha : Fixture a) (hb : Fixture b)
    (i j : Fin n) (s : Finset (Fin n)) :
    |partialDot a b i j s| ≤ 2^24 := by
  have hc : s.card ≤ n := by simpa using s.card_le_univ
  have h := partialDot_bound ha hb i j s
  have hc' : (s.card : Int) ≤ n := Int.ofNat_le.mpr hc
  have hn' : (n : Int) ≤ 2048 := Int.ofNat_le.mpr hn
  omega

/-- The zero-size reference has empty storage. -/
theorem empty_storage (a : Matrix 0) : ∀ p, a p = matmul a a p := by
  intro p
  exact Fin.elim0 p

end HelloJensen.Matmul
