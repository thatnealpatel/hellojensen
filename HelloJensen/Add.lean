module

public import Mathlib.Basic.ExistsUnique

@[expose] public section

namespace HelloJensen.Add

/-- The value contract: reject unequal lengths, otherwise add pointwise modulo 2^32.
Two empty inputs yield `some []`. Driver errors are outside this specification. -/
def addSpec (a b : List UInt32) : Option (List UInt32) :=
  if a.length = b.length then some (List.zipWith (· + ·) a b) else none

/-- Compute the rounded-up grid size in host (wide) arithmetic. Zero needs no launch. -/
def blockCount (n : Nat) : Nat := (n + 255) / 256

abbrev Thread (n : Nat) := Fin (blockCount n) × Fin 256

def index {n : Nat} (t : Thread n) : Nat := t.1.val * 256 + t.2.val

/-- In a partial final block the surplus lanes do not store. -/
def storeIndex (n : Nat) (t : Thread n) : Option Nat :=
  if index t < n then some (index t) else none

/-- Both the length argument and every computed thread index must fit in a UInt32. -/
def Supported (n : Nat) : Prop := n < 2^32

theorem index_fits {n : Nat} (hn : Supported n) (t : Thread n) : index t < 2^32 := by
  have hb := t.1.isLt
  have hl := t.2.isLt
  unfold Supported at hn
  unfold blockCount at hb
  unfold index
  omega

/-- The guarded store map has exactly one writer for every valid index. -/
theorem unique_writer {n i : Nat} (hi : i < n) :
    ∃! t : Thread n, storeIndex n t = some i := by
  let block : Fin (blockCount n) := ⟨i / 256, by unfold blockCount; omega⟩
  let lane : Fin 256 := ⟨i % 256, Nat.mod_lt _ (by decide)⟩
  refine ⟨(block, lane), ?_, ?_⟩
  · have h : index (n := n) (block, lane) = i := by
      change i / 256 * 256 + i % 256 = i
      omega
    simp [storeIndex, h, hi]
  · intro t ht
    unfold storeIndex at ht
    split at ht
    · have he := Option.some.inj ht
      unfold index at he
      have hl := t.2.isLt
      apply Prod.ext <;> apply Fin.ext
      · change t.1.val = i / 256
        omega
      · change t.2.val = i % 256
        omega
    · contradiction

end HelloJensen.Add
