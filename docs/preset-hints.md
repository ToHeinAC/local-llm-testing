# Preset questions: hints and reference answers

Grading notes for the presets in `llm_bench/prompts.py`. Kept out of the prompts so
models see no hints. Every preset label has a section here (checked by
`tests/test_prompts.py`).

## Story: lighthouse keeper

- Open-ended; no reference answer. Used mainly for throughput (tokens/s) on long output.
- Grade on coherence, consistent characters and setting, and an actual ending.

## Math: ABCDE x 4 = EDCBA

- Answer: 21978 × 4 = 87912. It is the only solution (checked by brute force).
- Proof outline: the product has 5 digits, so A ≤ 2. A is the last digit of 4·E, so it is
  even, so A = 2. 4·E ends in 2 and E ≥ 4·A = 8, so E = 8 (carry 3). No carry may reach
  the first digit, so B ≤ 2. B is the last digit of 4·D + 3, which is odd, so B = 1. That
  forces D = 7 and then C = 9.
- Weak answers: guess 21978 without showing why it is the only solution.

## Logic: three gods (da/ja)

- Standard answer: 3 questions.
- Key ideas: first find a god who is certainly not Random. Use embedded questions ("If I
  asked you Q, would you say 'ja'?") so that 'ja' means Q is true, whatever the god's
  truthfulness and whatever 'da'/'ja' means.
- Lower bound: there are 3! = 6 assignments, and 2 binary answers give at most 4 outcomes,
  so 2 questions cannot be enough when every god must answer 'da' or 'ja'.
- Also acceptable: the Rabern & Rabern 2-question solution, which uses questions that True
  or False cannot answer. Only accept it if the model states that it changes the rules.

## Logic: Kartografen-Gilde grid (DE)

- Answer: `S1: Gerber,Schmied,Weber,Bader` (unique, checked by brute force).
- Full arrangement, place 1 to 4: Tier Falke, Luchs, Dachs, Otter; Getränk Molke, Most, Met,
  Sud; Baum Linde, Birke, Ulme, Erle.
- Every one of the 12 clues is needed; dropping any one leaves several solutions.
- The answer must end with exactly that line, without spaces around the commas.
- Weak answers: treat "genau eine" as "mindestens eine", or stop at the first arrangement
  without checking all 12 clues.
- `llm_bench/tool_challenges_logic.py` holds a parked tool challenge on the same puzzle.

## Physics: bead on rotating hoop

- With θ measured from the bottom: L = ½·m·R²·(θ̇² + ω²·sin²θ) + m·g·R·cosθ.
- Equilibria: θ = 0 and θ = π always. When ω² > g/R there is also cosθ₀ = g/(R·ω²), a
  symmetric pair ±θ₀.
- Stability: the top (θ = π) is always unstable. The bottom is stable for ω² < g/R, with
  Ω² = g/R − ω². Above the critical speed the bottom is unstable and ±θ₀ are stable, with
  Ω² = ω² − g²/(R²·ω²) = ω²·sin²θ₀.
- At ω = √(g/R) there is a supercritical pitchfork bifurcation. The oscillation frequency
  goes to 0 there (critical slowing down).

## Physics: delta perturbation in square well

- Eigenstates: ψₙ = √(2/L)·sin(nπx/L), Eₙ = n²π²ħ²/(2mL²).
- First order: ΔEₙ = (2V₀/L)·sin²(nπ/2). That is 2V₀/L for odd n and 0 for even n, because
  even states have a node at L/2.
- Second order, ground state: only odd k ≥ 3 couple. The sum is
  E₁⁽²⁾ = −(8·m·V₀²/(π²ħ²))·Σ_{k odd ≥ 3} 1/(k² − 1).
- The series telescopes to 1/4, so E₁⁽²⁾ = −2·m·V₀²/(π²ħ²) ≈ −0.203·m·V₀²/ħ².
- Trap: V₀ multiplies a delta function, so it has units of energy × length. The result does
  not depend on L, so the unit V₀²·m·L²/ħ² requested in the prompt is dimensionally
  inconsistent. A strong answer notices this instead of forcing an L² into the result.

## Law: Pu-239 barrel as nuclear fuel (DE)

- Starting points: the definition of Kernbrennstoffe in § 2 Abs. 1 AtG (it lists Pu-239
  explicitly) and the small-quantity rule in § 2 Abs. 3 AtG, which treats material below
  15 g of fissile isotopes, or below a concentration of 15 g per 100 kg, as "sonstige
  radioaktive Stoffe" for the licensing rules.
- The question is built around this rule: 20 g is above 15 g, but 15 g/300 kg = 5 g/100 kg
  is below the concentration limit.
- A strong answer separates the definition ("is it a Kernbrennstoff?") from the licensing
  treatment, and reads the "oder" in the threshold correctly.
- Check the current wording of the AtG before grading. These notes were not checked
  against the statute text.

## Combinatorics: good permutations of 12

- Answer: |S_good| = 0.
- Erdős–Szekeres: every sequence of more than (r−1)(s−1) distinct numbers has an
  increasing subsequence of length r or a decreasing one of length s. With r = s = 3,
  every permutation of n ≥ 5 elements has a monotone subsequence of length 3. The
  fixed-point condition does not matter.
- The Catalan part is a distraction: avoiding 123 alone (or 321 alone) gives Cₙ
  permutations, but avoiding both gives 0 for n ≥ 5.
- Look for whether the model notices the bound early instead of trying to enumerate, and
  whether its final count agrees with its own reasoning.

## Combinatorics: fixed-point-free permutations of 4

- Answer: 4. The permutations are 2143, 2413, 3142 and 3412 (checked by brute force).
- Exactly 4 permutations of {1,2,3,4} avoid both 123 and 321, and none of them has a fixed
  point, so the fixed-point condition removes nothing.
- A strong answer gives a systematic case split (for example on the position of 1 or 4)
  that shows completeness, and checks each permutation for both patterns and for fixed
  points.
- Weak answers: miss one of the four, or include a permutation such as 1432 (fixed
  points 1 and 3, and 4,3,2 is decreasing).

## Code: asyncio sensor windows with late events

- Windows: [10k, 10k+10) per sensor, closed when the watermark passes the window end.
  Watermark = max event time seen − 30 s allowed lateness.
- The event that is 31 s late arrives after its window is closed, so it must be dropped (or
  sent to a side output). It must be handled the same way every time.
- Duplicates: deduplicate on (timestamp, sensor_id, value) or an event id. Bounded memory
  means the dedup set is evicted together with closed windows, not kept forever.
- Merging (Chan et al.): n = nₐ + n_b, δ = mean_b − meanₐ,
  mean = meanₐ + δ·n_b/n, M2 = M2ₐ + M2_b + δ²·nₐ·n_b/n.
- The Hypothesis test should split random float lists into random shards, merge them, and
  compare with a single pass using a relative tolerance of 1e-9. Use bounded float
  strategies, because huge magnitudes break the tolerance for any method.
- Grading: the code runs, the test passes, and the hand trace matches the real output when
  the 12-event example is executed. Typical failures: the late event handled
  inconsistently, duplicates counted twice, arithmetic slips in the trace.
