/- Zero imports. Each value channel is independent, so track one row of S.
   Abstract algebra covers the exact recurrence only, not fp32 log/exp or CUDA. -/
namespace CausalDelta
variable {K : Type} [Lean.Grind.CommRing K]

abbrev Vec (K : Type) := Nat → K

def dot (x y : Vec K) : Nat → K
  | 0 => 0
  | n+1 => dot x y n + x n * y n

structure Token (K : Type) where
  alpha : K
  beta : K
  key : Vec K
  value : K

def write (p : Token K) (read : Vec K → K) : K :=
  p.beta * (p.value - p.alpha * read p.key)

def step (n : Nat) (s : Vec K) (p : Token K) : Vec K :=
  fun i => p.alpha * s i + write p (fun q => dot s q n) * p.key i

def state (n : Nat) (s : Vec K) (stream : Nat → Token K) : Nat → Vec K
  | 0 => s
  | t+1 => step n (state n s stream t) (stream t)

-- A lower-triangular history in query coordinates. Each earlier innovation
-- is transported through exactly the subsequent alpha factors.
def history (n : Nat) (s : Vec K) (stream : Nat → Token K) : Nat → Vec K → K
  | 0, q => dot s q n
  | t+1, q =>
    let p := stream t
    let read := history n s stream t
    p.alpha * read q + write p read * dot p.key q n

theorem dotUpdate (a e : K) (s k q : Vec K) (n : Nat) :
    dot (fun i => a * s i + e * k i) q n = a * dot s q n + e * dot k q n := by
  induction n with
  | zero => simp only [dot]; grind
  | succ n ih => simp only [dot, ih]; grind

theorem historyMatchesState (n : Nat) (s : Vec K) (stream : Nat → Token K)
    (t : Nat) (q : Vec K) : history n s stream t q = dot (state n s stream t) q n := by
  induction t generalizing q with
  | zero => rfl
  | succ t ih =>
    rw [state]
    unfold step
    rw [dotUpdate]
    simp only [history, write, ih]

theorem sameReadOnPrefix (n : Nat) (s : Vec K) (x y : Nat → Token K)
    (t : Nat) (h : ∀ i, i < t → x i = y i) (q : Vec K) :
    history n s x t q = history n s y t q := by
  induction t generalizing q with
  | zero => rfl
  | succ t ih =>
    have prior : ∀ i, i < t → x i = y i := fun i hi => h i (Nat.lt_succ_of_lt hi)
    simp only [history, write, h t (Nat.lt_succ_self t), ih prior]

-- Rolling surprise rank. t is zero based. The padded part supplies
-- no smaller scores, so we only count valid positions.
def smaller (x : Nat → Nat) (t : Nat) : Nat → Nat
  | 0 => 0
  | w+1 => smaller x t w + (if w ≤ t ∧ x (t-w) < x t then 1 else 0)

def active (x : Nat → Nat) (t w cutoff : Nat) : Prop := cutoff < 1 + smaller x t w

theorem rankCausal (x y : Nat → Nat) (t w cutoff : Nat) (h : ∀ i, i ≤ t → x i = y i) :
    active x t w cutoff ↔ active y t w cutoff := by
  have he : smaller x t w = smaller y t w := by
    induction w with
    | zero => rfl
    | succ w ih => simp only [smaller, ih, h t (Nat.le_refl _), h (t-w) (Nat.sub_le t w)]
  simp only [active, he]

-- No differentiability, continuity or symmetry of F,G is needed for inversion.
theorem invertCoupling (f g : K → K) (x y : K) :
    let u := x + f y
    let v := y + g u
    (u - f (v - g u), v - g u) = (x, y) := by
  dsimp
  have cancel (a b : K) : a + b - b = a := by grind
  rw [cancel, cancel]

#print axioms dotUpdate
#print axioms historyMatchesState
#print axioms sameReadOnPrefix
#print axioms rankCausal
#print axioms invertCoupling
end CausalDelta
