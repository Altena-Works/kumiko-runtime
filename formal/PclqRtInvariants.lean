/-
  Kumiko Runtime (krt) v1 — PCLQ-RT v1 Runtime Format Formal Invariants
  =====================================================================
  Axiom-clean Lean 4 formal verification (zero warnings, zero sorry / admit /
  native_decide / custom axioms; standard Lean kernel axioms only):
    1. `polar_kronecker_transpose`: Exact Polar Kronecker Transpose Theorem —
       for all power-of-two tile dimensions `(2^a, 2^b)` (including `128x128`
       and `64x256` for `N = 16,384`), row-major Kronecker Polar transform
       commutes identically with matrix transpose:
         polar(vec(U^T)) = vec((polar(U))^T)
    2. `swar_spread_ps4_exact`: Branchless 1-multiply 4-lane `+2*ps` bit spread
       `(ps4 * 0x00408102) &&& 0x02020202` places bit `k` of `ps4` at bit `8*k+1`
       for all `ps4 < 16` with zero inter-lane interference.
    3. `swar_spread_neg4_exact`: Branchless 1-multiply 4-lane sign mask spread
       `((neg4 * 0x00204081) &&& 0x01010101) * 0xFF` expands bit `k` of `neg4`
       to byte `k` (`0xFF` or `0x00`) for all `neg4 < 16`.
    4. `swar_odd_byte_add2ps_neg_no_carry`: For every integer `q in [-15, 15]`,
       `ps in {0, 1}`, and `neg in {0, 1}`, the two's-complement byte
       `b0 = (8*q + 1) mod 256` has bit 1 = 0 (carry-free OR `+2*ps`) and
       remains odd (`b != 0`), so `(b ^^^ 0xFF) + 1 < 256` produces ZERO carry
       across packed 32-bit SWAR lanes and equals exact signed negation.
    5. `dual_ended_word_slice_disjoint`: 32-bit word-aligned dual-ended lane
       slices (`p_fwd++` vs `--p_bwd`) are strictly disjoint and in-bounds
       whenever `nf + nb <= w_end - w_start`.
-/

namespace PclqRtV1

-- =============================================================================
-- 1. Exact Polar Kronecker Transpose Theorem (Arbitrary 2^a x 2^b Tiles)
-- =============================================================================

/-- Recursive n-stage Kronecker Polar transform `G_2^{\otimes n}` over `Bool`
    on bit-indexed functions `u : Nat -> Bool` (evaluated on indices `< 2^n`).
    At stage `n+1`, the top half (`bit n = 0`) XORs with the bottom half
    (`bit n = 1`), matching `polar_cta_16384` and `polar_warp_16384`. -/
def polarEval : (n : Nat) → (Nat → Bool) → Nat → Bool
  | 0, u, i => u i
  | n + 1, u, i =>
      if i < 2 ^ n then
        xor (polarEval n u i) (polarEval n (fun j => u (j + 2 ^ n)) i)
      else
        polarEval n (fun j => u (j + 2 ^ n)) (i - 2 ^ n)

/-- Separable 2D Kronecker Polar transform on a `2^a x 2^b` matrix `U(r, c)`:
    apply `G_2^{\otimes a}` along rows and `G_2^{\otimes b}` along columns. -/
def polar2D (a b : Nat) (U : Nat → Nat → Bool) (r c : Nat) : Bool :=
  polarEval a (fun r' => polarEval b (fun c' => U r' c') c) r

/-- Row-major flattening of a matrix with `2^b` columns. -/
def flatten2D (b : Nat) (U : Nat → Nat → Bool) (idx : Nat) : Bool :=
  U (idx / 2 ^ b) (idx % 2 ^ b)

/-- Polar transform commutes with linear XOR of input functions. -/
theorem polarEval_xor (n : Nat) (u v : Nat → Bool) (i : Nat) :
    polarEval n (fun j => xor (u j) (v j)) i = xor (polarEval n u i) (polarEval n v i) := by
  induction n generalizing u v i with
  | zero => rfl
  | succ n ih =>
      simp only [polarEval]
      by_cases h : i < 2 ^ n
      · simp only [h, ↓reduceIte]
        rw [ih u v i, ih (fun j => u (j + 2 ^ n)) (fun j => v (j + 2 ^ n)) i]
        cases polarEval n u i <;> cases polarEval n v i <;>
        cases polarEval n (fun j => u (j + 2 ^ n)) i <;>
        cases polarEval n (fun j => v (j + 2 ^ n)) i <;> rfl
      · simp only [h, ↓reduceIte]
        exact ih (fun j => u (j + 2 ^ n)) (fun j => v (j + 2 ^ n)) (i - 2 ^ n)

/-- Row-major 1D Polar of size `2^(a + b)` equals separable 2D Polar `(2^a) x (2^b)`. -/
theorem polarEval_flatten (a b : Nat) (U : Nat → Nat → Bool) (r c : Nat)
    (hr : r < 2 ^ a) (hc : c < 2 ^ b) :
    polarEval (a + b) (flatten2D b U) (r * 2 ^ b + c) = polar2D a b U r c := by
  induction a generalizing U r with
  | zero =>
      have hr0 : r = 0 := by
        simp at hr
        omega
      subst hr0
      simp only [Nat.zero_add, Nat.zero_mul, polar2D, polarEval]
      have hfun : ∀ (k : Nat) (f g : Nat → Bool) (x : Nat),
          (∀ j, j < 2 ^ k → f j = g j) → x < 2 ^ k → polarEval k f x = polarEval k g x := by
        intro k
        induction k with
        | zero =>
            intro f g x hf hx
            exact hf x hx
        | succ k ihk =>
            intro f g x hf hx
            simp only [polarEval]
            by_cases hlt : x < 2 ^ k
            · simp only [hlt, ↓reduceIte]
              rw [ihk f g x (fun j hj => hf j (by rw [Nat.pow_succ]; omega)) hlt]
              rw [ihk (fun j => f (j + 2 ^ k)) (fun j => g (j + 2 ^ k)) x
                    (fun j hj => hf (j + 2 ^ k) (by rw [Nat.pow_succ]; omega)) hlt]
            · simp only [hlt, ↓reduceIte]
              have hx' : x - 2 ^ k < 2 ^ k := by rw [Nat.pow_succ] at hx; omega
              exact ihk (fun j => f (j + 2 ^ k)) (fun j => g (j + 2 ^ k)) (x - 2 ^ k)
                (fun j hj => hf (j + 2 ^ k) (by rw [Nat.pow_succ]; omega)) hx'
      exact hfun b (flatten2D b U) (U 0) c (fun j hj => by
        unfold flatten2D
        rw [Nat.div_eq_of_lt hj, Nat.mod_eq_of_lt hj]) hc
  | succ a ih =>
      have hadd : a + 1 + b = (a + b) + 1 := by omega
      rw [hadd]
      simp only [polarEval, polar2D]
      have hpow : 2 ^ (a + b) = 2 ^ a * 2 ^ b := Nat.pow_add 2 a b
      have hshift_fn : (fun j => flatten2D b U (j + 2 ^ (a + b))) =
          flatten2D b (fun r' c' => U (r' + 2 ^ a) c') := by
        funext j
        unfold flatten2D
        rw [hpow]
        have hpos : 0 < 2 ^ b := Nat.pow_pos (by decide : 0 < 2)
        rw [Nat.add_mul_div_right j (2 ^ a) hpos, Nat.add_mul_mod_self_right]
      by_cases hra : r < 2 ^ a
      · have hlt : r * 2 ^ b + c < 2 ^ (a + b) := by
          rw [hpow]
          have h1 : (r + 1) * 2 ^ b ≤ 2 ^ a * 2 ^ b := Nat.mul_le_mul_right (2 ^ b) hra
          rw [Nat.add_mul, Nat.one_mul] at h1
          omega
        simp only [hlt, hra, ↓reduceIte, hshift_fn]
        have h1 := ih U r hra
        have h2 := ih (fun r' c' => U (r' + 2 ^ a) c') r hra
        unfold polar2D at h1 h2
        rw [h1, h2]
      · have hge : ¬ (r * 2 ^ b + c < 2 ^ (a + b)) := by
          rw [hpow]
          have h1 : 2 ^ a * 2 ^ b ≤ r * 2 ^ b := Nat.mul_le_mul_right (2 ^ b) (by omega)
          omega
        simp only [hge, hra, ↓reduceIte, hshift_fn]
        have hr' : r - 2 ^ a < 2 ^ a := by rw [Nat.pow_succ] at hr; omega
        have hsub : r * 2 ^ b + c - 2 ^ (a + b) = (r - 2 ^ a) * 2 ^ b + c := by
          rw [hpow, Nat.sub_mul]
          have hle : 2 ^ a * 2 ^ b ≤ r * 2 ^ b := Nat.mul_le_mul_right (2 ^ b) (by omega)
          omega
        rw [hsub]
        have h2 := ih (fun r' c' => U (r' + 2 ^ a) c') (r - 2 ^ a) hr'
        unfold polar2D at h2
        exact h2

/-- Fubini/commutativity of the 2D Kronecker Polar transform: row-then-column equals
    column-then-row, i.e., `polar2D b a (U^T) c r = polar2D a b U r c`. -/
theorem polar2D_transpose (a b : Nat) (U : Nat → Nat → Bool) (r c : Nat) :
    polar2D b a (fun c' r' => U r' c') c r = polar2D a b U r c := by
  induction a generalizing U r with
  | zero =>
      simp only [polar2D, polarEval]
  | succ a ih =>
      unfold polar2D
      by_cases hlt : r < 2 ^ a
      · have hstep : polarEval b (fun c' => polarEval (a + 1) (fun r' => U r' c') r) c =
            polarEval b (fun c' => xor (polarEval a (fun r' => U r' c') r)
                                       (polarEval a (fun r' => U (r' + 2 ^ a) c') r)) c := by
          congr 1
          funext c'
          simp only [polarEval, hlt, ↓reduceIte]
        rw [hstep, polarEval_xor]
        have h1 := ih U r
        have h2 := ih (fun r' c' => U (r' + 2 ^ a) c') r
        unfold polar2D at h1 h2
        rw [h1, h2]
        simp only [polarEval, hlt, ↓reduceIte]
      · have hstep : polarEval b (fun c' => polarEval (a + 1) (fun r' => U r' c') r) c =
            polarEval b (fun c' => polarEval a (fun r' => U (r' + 2 ^ a) c') (r - 2 ^ a)) c := by
          congr 1
          funext c'
          simp only [polarEval, hlt, ↓reduceIte]
        rw [hstep]
        have h2 := ih (fun r' c' => U (r' + 2 ^ a) c') (r - 2 ^ a)
        unfold polar2D at h2
        rw [h2]
        simp only [polarEval, hlt, ↓reduceIte]

/-- Main Theorem 1: Exact Polar Kronecker Transpose Theorem.
    Transposing a `(2^a x 2^b)` tile before 1D row-major Polar transform produces
    the exact transpose of applying 1D row-major Polar transform first.
    Instantiate `(a, b) = (7, 7)` for `128x128` and `(6, 8)` for `64x256`. -/
theorem polar_kronecker_transpose (a b : Nat) (U : Nat → Nat → Bool) (r c : Nat)
    (hr : r < 2 ^ a) (hc : c < 2 ^ b) :
    polarEval (b + a) (flatten2D a (fun c' r' => U r' c')) (c * 2 ^ a + r) =
    polarEval (a + b) (flatten2D b U) (r * 2 ^ b + c) := by
  rw [polarEval_flatten b a (fun c' r' => U r' c') c r hc hr]
  rw [polarEval_flatten a b U r c hr hc]
  exact polar2D_transpose a b U r c

-- =============================================================================
-- 2 & 3. Branchless 1-Multiply 4-Lane SWAR Spread Identities
-- =============================================================================

/-- Theorem 2: `(ps4 * 0x00408102) & 0x02020202` expands the 4 bits of `ps4`
    directly into bit 1 of each byte (`0x02` per lane) with zero carry/collision. -/
theorem swar_spread_ps4_exact :
    ∀ ps4 : Fin 16,
      let v : Nat := ps4.val
      let spread := (v * 0x00408102) &&& 0x02020202
      let expected :=
        ((v &&& 1) <<< 1) +
        (((v >>> 1) &&& 1) <<< 9) +
        (((v >>> 2) &&& 1) <<< 17) +
        (((v >>> 3) &&& 1) <<< 25)
      spread = expected := by
  decide

/-- Theorem 3: `((neg4 * 0x00204081) & 0x01010101) * 0xFF` expands the 4 bits of
    `neg4` directly into 4 full byte masks (`0xFF` / `0x00`) with zero collision. -/
theorem swar_spread_neg4_exact :
    ∀ neg4 : Fin 16,
      let v : Nat := neg4.val
      let nl := (v * 0x00204081) &&& 0x01010101
      let mask := nl * 0xFF
      let expected :=
        (if (v &&& 1) = 1 then 0x000000FF else 0) +
        (if ((v >>> 1) &&& 1) = 1 then 0x0000FF00 else 0) +
        (if ((v >>> 2) &&& 1) = 1 then 0x00FF0000 else 0) +
        (if ((v >>> 3) &&& 1) = 1 then 0xFF000000 else 0)
      mask = expected := by
  decide

-- =============================================================================
-- 4. Carry-Free Odd-Byte SWAR `+2*ps` and Two's-Complement Negation
-- =============================================================================

/-- Theorem 4: For every core Mode-A weight `q in [-15, 15]` (checked over all
    31 signed values `q_idx in Fin 31`, `q = q_idx - 15`) and `ps, neg in {0, 1}`:
    (a) `b_base = (8*q + 1) mod 256` has bit 1 = 0, so `b_base ||| (2*ps) = (8*q + 2*ps + 1) mod 256`,
    (b) `b_ps` is strictly nonzero and odd, so `(b_ps ^^^ 0xFF) + 1 < 256` (ZERO carry into next byte!),
    (c) the resulting unsigned byte matches exact signed `(-1)^neg * (8*q + 2*ps + 1) mod 256`. -/
theorem swar_odd_byte_add2ps_neg_no_carry :
    ∀ (qi : Fin 31) (ps neg : Fin 2),
      let q : Int := (qi.val : Int) - 15
      let b_base : Nat := ((8 * q + 1) % 256).toNat
      let b_ps : Nat := b_base ||| (2 * ps.val)
      let b_out : Nat := if neg.val = 1 then (b_ps ^^^ 0xFF) + 1 else b_ps
      let w_exact : Int := if neg.val = 1 then -(8 * q + 2 * (ps.val : Int) + 1)
                           else (8 * q + 2 * (ps.val : Int) + 1)
      (b_base &&& 2 = 0) ∧
      (b_ps % 2 = 1) ∧
      (b_out < 256) ∧
      (b_out = (w_exact % 256).toNat) := by
  decide

-- =============================================================================
-- 5. 32-Bit Word-Aligned Dual-Ended Lane Slice Disjointness
-- =============================================================================

/-- Theorem 5: In `PCLQ-RT v1`, lane `l` owns `uint32_t` slice `[w_start, w_end)`.
    Forward stream A writes `nf` words at `[w_start, w_start + nf)` (`p_fwd++`);
    reversed backward stream B writes `nb` words at `[w_end - nb, w_end)` (`--p_bwd`).
    Whenever `nf + nb <= w_end - w_start`, every forward word index `i` is strictly
    below every backward word index `j` and both remain inside `[w_start, w_end)`. -/
theorem dual_ended_word_slice_disjoint (w_start w_end nf nb i j : Nat)
    (h_order : w_start ≤ w_end)
    (h_fit : nf + nb ≤ w_end - w_start)
    (hi_lo : w_start ≤ i)
    (hi_hi : i < w_start + nf)
    (hj_lo : w_end - nb ≤ j)
    (hj_hi : j < w_end) :
    i < j ∧ i < w_end ∧ w_start ≤ j := by
  omega

-- =============================================================================
-- 6. v2 Persistent Stream-K Exact Partition & Tile Owner Invariants
-- =============================================================================

/-- Theorem 6: Persistent Stream-K contiguous tile partitioning across `G` CTAs
    covering `W` work tiles (`0 < G ≤ W`) starts at `0`, ends at `W`, has zero
    gaps or overlaps (`wBegin (c+1) = wEnd c`), and assigns ≥ 1 tile to every CTA. -/
theorem streamk_partition_exact_cover (W G : Nat) (hG : 0 < G) (hGW : G ≤ W) :
    let wBegin := fun c => (c * W) / G
    let wEnd   := fun c => ((c + 1) * W) / G
    wBegin 0 = 0 ∧
    wEnd (G - 1) = W ∧
    (∀ c, wBegin (c + 1) = wEnd c) ∧
    (∀ c, c < G → wBegin c < wEnd c) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp
  · have hG1 : G - 1 + 1 = G := by omega
    rw [hG1, Nat.mul_div_right W hG]
  · intro c
    rfl
  · intro c _
    have h1 : (c + 1) * W = c * W + W := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [h1]
    have h2 : c * W + G ≤ c * W + W := Nat.add_le_add_left hGW (c * W)
    have h3 : (c * W + G) / G ≤ (c * W + W) / G := Nat.div_le_div_right h2
    rw [Nat.add_div_right (c * W) hG] at h3
    omega

/-- Theorem 7: Closed-form Stream-K tile owner `c = ((t + 1) * G - 1) / W`
    satisfies `c < G` and `wBegin c ≤ t < wEnd c` for every tile `t < W` (`0 < G`). -/
theorem streamk_tile_owner_exact (W G t : Nat) (hG : 0 < G) (ht : t < W) :
    let c := ((t + 1) * G - 1) / W
    c < G ∧ (c * W) / G ≤ t ∧ t < ((c + 1) * W) / G := by
  dsimp only
  have hW : 0 < W := by omega
  have hpos : 0 < (t + 1) * G := Nat.mul_pos (by omega) hG
  have h_div_lo : (((t + 1) * G - 1) / W) * W ≤ (t + 1) * G - 1 :=
    Nat.div_mul_le_self ((t + 1) * G - 1) W
  have h_div_hi : (t + 1) * G - 1 < (((t + 1) * G - 1) / W + 1) * W := by
    have hdm := Nat.div_add_mod ((t + 1) * G - 1) W
    have hmod := Nat.mod_lt ((t + 1) * G - 1) hW
    have hmul : (((t + 1) * G - 1) / W + 1) * W = W * (((t + 1) * G - 1) / W) + W := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  refine ⟨?_, ?_, ?_⟩
  · have h_lt_WG : (t + 1) * G - 1 < W * G := by
      have h1 : (t + 1) * G ≤ W * G := Nat.mul_le_mul_right G (by omega)
      omega
    exact Nat.div_lt_of_lt_mul h_lt_WG
  · have h_le : (((t + 1) * G - 1) / W) * W < G * (t + 1) := by
      rw [Nat.mul_comm G (t + 1)]
      omega
    have h_lt : ((((t + 1) * G - 1) / W) * W) / G < t + 1 := Nat.div_lt_of_lt_mul h_le
    omega
  · have h_ge : (t + 1) * G ≤ (((t + 1) * G - 1) / W + 1) * W := by omega
    have h_le : t + 1 ≤ ((((t + 1) * G - 1) / W + 1) * W) / G := (Nat.le_div_iff_mul_le hG).mpr h_ge
    omega

-- =============================================================================
-- 7. v2 Barrett FastDiv, Paged KV Sliding Window, and Q4_0 Zero-Borrow Identity
-- =============================================================================

/-- Theorem 8: General Barrett Reciprocal Exactness (`(u * magic) / 2^E = u / d`). -/
theorem barrett_fastdiv_exact (u d magic E : Nat)
    (h_lo : 2 ^ E ≤ magic * d)
    (h_err : (u / d) * (magic * d - 2 ^ E) + (u % d) * magic < 2 ^ E) :
    (u * magic) / 2 ^ E = u / d := by
  have h2E : 0 < 2 ^ E := Nat.pow_pos (by decide : 0 < 2)
  have hu : u = (u / d) * d + (u % d) := by
    have := Nat.div_add_mod u d
    rw [Nat.mul_comm] at this
    omega
  have h_expand : u * magic = 2 ^ E * (u / d) + ((u / d) * (magic * d - 2 ^ E) + (u % d) * magic) := by
    have h1 : u * magic = (u / d) * (magic * d) + (u % d) * magic := by
      conv => lhs; rw [hu]
      rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm d magic]
    have h2 : (u / d) * (magic * d) = 2 ^ E * (u / d) + (u / d) * (magic * d - 2 ^ E) := by
      rw [Nat.mul_comm (2 ^ E) (u / d), ← Nat.mul_add, Nat.add_sub_cancel' h_lo]
    omega
  rw [h_expand, Nat.mul_add_div h2E, Nat.div_eq_of_lt h_err, Nat.add_zero]

/-- Theorem 9: Paged KV Sliding-Window bounds (`t_start` and page index ordering). -/
theorem paged_kv_swa_window_bounds (cur_len W : Nat) (hL : 0 < cur_len) (hW : 0 < W) :
    let t_start := if cur_len > W then cur_len - W else 0
    t_start < cur_len ∧
    cur_len - t_start ≤ W ∧
    t_start / 16 ≤ (cur_len - 1) / 16 := by
  dsimp only
  split
  · refine ⟨by omega, by omega, Nat.div_le_div_right (by omega)⟩
  · refine ⟨by omega, by omega, Nat.div_le_div_right (by omega)⟩

/-- Theorem 10: Q4_0 Zero-Borrow Offset-Nibble Dot Product Identity (`(q+8)*x - 8*x = q*x`)
    and strict unsigned 4-bit range `[1..15]` for every signed 4-bit weight `q in [-7, 7]`. -/
theorem q4_offset_dot_identity (qi : Fin 15) (x : Int) :
    let q : Int := (qi.val : Int) - 7
    let u : Int := q + 8
    (1 ≤ u ∧ u ≤ 15) ∧ (u * x - 8 * x = q * x) := by
  dsimp only
  constructor
  · omega
  · have hsub : ((qi.val : Int) - 7 + 8) * x - 8 * x = (((qi.val : Int) - 7 + 8) - 8) * x := by
      rw [Int.sub_mul]
    rw [hsub]
    congr 1
    omega

-- =============================================================================
-- 8. v3 Noesis-Halo Strict O(1) Working Desk, Ring Slot, Multiplicity & Async Double Buffer
-- =============================================================================

/-- Theorem 11: Strict O(1) Tier-0 Working Desk Partitioning.
    Given `sink_len <= recall_base`, `window_base = recall_base + recall_slots`,
    and `desk_cap = window_base + window_size`, the three desk partitions
    (Sink `[0, sink_len)`, Recall `[recall_base, window_base)`, and
    Circular Window `[window_base, desk_cap)`) are pairwise disjoint and every
    valid slot stays strictly below `desk_cap`, independent of stream length `T`. -/
theorem halo_working_desk_o1_bound
    (sink_len recall_base recall_slots window_size s_sink s_rec s_win : Nat)
    (h_align : sink_len ≤ recall_base)
    (h_sink : s_sink < sink_len)
    (h_rec_lo : recall_base ≤ s_rec)
    (h_rec_hi : s_rec < recall_base + recall_slots)
    (h_win_lo : recall_base + recall_slots ≤ s_win)
    (h_win_hi : s_win < recall_base + recall_slots + window_size) :
    let desk_cap := recall_base + recall_slots + window_size
    s_sink < s_rec ∧ s_rec < s_win ∧ s_sink < desk_cap ∧ s_rec < desk_cap ∧ s_win < desk_cap := by
  dsimp only
  omega

/-- Theorem 12: Circular Window Ring Write Slot Exactness & Boundedness.
    For any monotonic token position `t >= sink_len` and `window_size > 0`,
    `slot = window_base + ((t - sink_len) % window_size)` stays strictly inside
    `[window_base, window_base + window_size)` for all `t ∈ Nat`. -/
theorem halo_ring_write_slot_exact
    (sink_len window_base window_size t : Nat)
    (hW : 0 < window_size) :
    let slot := window_base + ((t - sink_len) % window_size)
    window_base ≤ slot ∧ slot < window_base + window_size := by
  dsimp only
  have hmod : (t - sink_len) % window_size < window_size := Nat.mod_lt (t - sink_len) hW
  omega

/-- Helper: repeated addition `repSum m x = x + x + ... + x` (`m` copies). -/
def repSum : Nat → Int → Int
  | 0, _     => 0
  | k + 1, x => repSum k x + x

/-- Theorem 13: Exact Multiplicity Weighting Identity (`+log(m)` Conservation).
    Repeating a key/value unnormalized weight `w` and numerator `w * v` exactly `m`
    times in attention (`repSum m w` and `repSum m (w * v)`) equals storing one
    representative with weight `m * w` (corresponding to shifting its pre-softmax
    logit by `+log(m)`). -/
theorem halo_multiplicity_conservation (m : Nat) (w v : Int) :
    repSum m w = (m : Int) * w ∧ repSum m (w * v) = ((m : Int) * w) * v := by
  have hrep : ∀ (n : Nat) (x : Int), repSum n x = (n : Int) * x := by
    intro n x
    induction n with
    | zero => simp [repSum]
    | succ k ih =>
      simp only [repSum, ih]
      have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
      rw [hcast, Int.add_mul, Int.one_mul]
  constructor
  · exact hrep m w
  · rw [hrep m (w * v), Int.mul_assoc]

/-- Theorem 14: Async Spatial Index Double-Buffer Race-Freedom.
    For any swap counter `idx : Nat`, the reader slot `active = idx % 2` and the
    side-stream writer slot `write = (idx + 1) % 2` are strictly in `{0, 1}` and
    disjoint (`active ≠ write`), and swapping advances `active` to `write`. -/
theorem spatial_index_double_buffer_race_free (idx : Nat) :
    let active := idx % 2
    let write  := (idx + 1) % 2
    active < 2 ∧ write < 2 ∧ active ≠ write ∧ (idx + 1) % 2 = write := by
  dsimp only
  omega

/-- Theorem 15: Exact Collision-Free SWA Circular Ring for Hybrid Models.
    When an SWA layer uses circular ring capacity `C >= W + M` (`C > 0`), any two
    distinct tokens `t1 < t2` simultaneously live across the active sliding window
    and current prefill chunk (`t2 - t1 < C`) map to strictly distinct ring slots
    (`t1 % C ≠ t2 % C`), guaranteeing zero overwrite collision for all `t ∈ Nat`. -/
theorem swa_ring_no_collision (C t1 t2 : Nat) (_hC : 0 < C)
    (hlt : t1 < t2) (hspan : t2 - t1 < C) :
    t1 % C ≠ t2 % C := by
  intro heq
  have h1 := Nat.div_add_mod t1 C
  have h2 := Nat.div_add_mod t2 C
  cases Nat.lt_or_ge (t1 / C) (t2 / C) with
  | inl hq =>
    have hm := Nat.mul_le_mul_left C hq
    rw [Nat.mul_succ] at hm
    omega
  | inr hge =>
    have hm := Nat.mul_le_mul_left C hge
    omega

-- =============================================================================
-- 9. v4 MODE_D_NP4P1 Exact Sign Absorption, Carry-Free Bias-31 & Speculative Bounds
-- =============================================================================

/-- Theorem 16: Exact Sign-Plane Absorption & Escape Splitting in `MODE_D_NP4P1`.
    Absorbing the Polar sign plane `ng` into `kp = if ng then -2*q + 7 else 2*q + 8`
    while keeping only the single raw Polar plane `ps_pol = xor ps ng` reproduces the
    exact PCLQ lattice integer `(-1)^ng * (8*q + 2*ps + 1)` with zero error, and
    splitting `kp` into 4-bit nibble `c4 ∈ [0..15]` plus escape delta `dk = kp - c4`
    preserves exactness for every `q ∈ Int`. -/
theorem np4p1_neg_absorption_exact (q : Int) (ps ng : Bool) :
    let ps_pol : Bool := xor ps ng
    let ps_i : Int := if ps then 1 else 0
    let psp_i : Int := if ps_pol then 1 else 0
    let kp : Int := if ng then -2 * q + 7 else 2 * q + 8
    let c4 : Int := if 0 ≤ kp ∧ kp ≤ 14 then kp else 15
    let dk : Int := kp - c4
    let w_orig : Int := (if ng then -1 else 1) * (8 * q + 2 * ps_i + 1)
    (4 * kp + 2 * psp_i - 31 = w_orig) ∧
    ((4 * c4 + 2 * psp_i - 31) + 4 * dk = w_orig) := by
  intro ps_pol ps_i psp_i kp c4 dk w_orig
  have h1 : 4 * kp + 2 * psp_i - 31 = w_orig := by
    cases ps <;> cases ng <;> simp [ps_pol, ps_i, psp_i, kp, w_orig] <;> omega
  have h2 : (4 * c4 + 2 * psp_i - 31) + 4 * dk = 4 * kp + 2 * psp_i - 31 := by
    dsimp only [dk]
    omega
  exact ⟨h1, h2.trans h1⟩

/-- Theorem 17: Carry-Free SWAR Signed-Bias `-31` Trick in `k_krt_unpack_np4p1_nk`.
    For every 4-bit base nibble `c4 ∈ [0..15]` and single Polar bit `ps_pol ∈ [0..1]`,
    `u = 4 * c4 + 2 * ps_pol ∈ [0..62]` satisfies `u + 97 ∈ [97..159] < 256` (so adding
    `0x61616161` across 4 packed byte lanes causes ZERO inter-byte carry) and XORing
    with `0x80` produces the exact two's-complement int8 representation of `u - 31`. -/
theorem np4p1_swar_bias31_no_carry (c4 : Fin 16) (ps_pol : Bool) :
    let u : Nat := 4 * c4.val + (if ps_pol then 2 else 0)
    let b : Nat := (u + 97) ^^^ 128
    let s8 : Int := if b < 128 then (b : Int) else (b : Int) - 256
    u + 97 < 256 ∧ b < 256 ∧ s8 = (u : Int) - 31 := by
  revert c4 ps_pol
  decide

/-- Theorem 18: Speculative Chain Greedy Verification Forward Progress & KV Bound.
    For any `K`-token draft chain (`K ≥ 0`) with `n_acc ≤ K` accepted draft tokens,
    emitting `n_acc` matched drafts plus 1 verified bonus/correction token always
    advances the sequence by `emitted = n_acc + 1 ∈ [1, K + 1]` and never exceeds
    the `K + 1` KV slots written by `krt_engine_spec_step`. -/
theorem spec_chain_greedy_bounds (K n_acc : Nat) (hacc : n_acc ≤ K) :
    let emitted := n_acc + 1
    1 ≤ emitted ∧ emitted ≤ K + 1 := by
  dsimp only
  omega

end PclqRtV1

-- Explicit Axiom Audit (must contain ONLY standard Lean kernel axioms)
#print axioms PclqRtV1.polar_kronecker_transpose
#print axioms PclqRtV1.swar_spread_ps4_exact
#print axioms PclqRtV1.swar_spread_neg4_exact
#print axioms PclqRtV1.swar_odd_byte_add2ps_neg_no_carry
#print axioms PclqRtV1.dual_ended_word_slice_disjoint
#print axioms PclqRtV1.streamk_partition_exact_cover
#print axioms PclqRtV1.streamk_tile_owner_exact
#print axioms PclqRtV1.barrett_fastdiv_exact
#print axioms PclqRtV1.paged_kv_swa_window_bounds
#print axioms PclqRtV1.q4_offset_dot_identity
#print axioms PclqRtV1.halo_working_desk_o1_bound
#print axioms PclqRtV1.halo_ring_write_slot_exact
#print axioms PclqRtV1.halo_multiplicity_conservation
#print axioms PclqRtV1.spatial_index_double_buffer_race_free
#print axioms PclqRtV1.swa_ring_no_collision
#print axioms PclqRtV1.np4p1_neg_absorption_exact
#print axioms PclqRtV1.np4p1_swar_bias31_no_carry
#print axioms PclqRtV1.spec_chain_greedy_bounds
