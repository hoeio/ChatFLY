# 0015. Phase 10: memory capacity

- Status: Accepted (gate approved by the user 2026-12-14)
- Date: 2026-12-13

## Context

- In 9b the chained-key memory held about 100 facts at 1.000. At about 300 facts some question forms fell below 0.97 on some seeds, and 128000 → 256000 memory KCs helped only a little (ADR 0014).
- 9f showed that capacity also limits the spiking memory.
- The user agreed to make capacity Phase 10 (2026-12-08). The 9f probe closed as a report (2026-12-13).
- Literature on forgetting and sparse-coding capacity: `docs/04-research-notes.md` (2026-12-13, search summaries only).

## Step 1: the baseline curve (2026-12-13)

`configs/phase10_curve.yaml`, `results/20261213-221802_phase10_curve_s0`.

- **Setup:** the 9b agent: grammar fly, chained-key memory with 128000 KCs, threshold 0.5; render speaks. Selection seeds 20–22. About a third of the turns tell a fact, so 300 / 1000 / 2000 turns are about 100 / 300 / 600 facts.
- **Comparison:** `ideal` is the same memory with a perfect binder (a hash).
- **Results** (mean / worst seed):

| turns | all (fly) | known questions | unknown declined | all (ideal binder) | known (ideal) | declined (ideal) |
|---|---|---|---|---|---|---|
| 300 | 1.000 / 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1000 | 0.995 / 0.994 | 0.987 / 0.982 | 0.991 / 0.986 | 0.998 | 0.994 | 1.000 |
| 2000 | 0.941 / 0.931 | 0.921 / 0.905 | 0.762 / 0.713 | 0.949 | 0.929 | 0.725 |

- **The binder is not the limit.** The perfect binder is no better at 2000 turns. The loss is in the recall fly.
- **Kinds of error** (seed 20, 2000 turns):
  - phrases cut short: END read too early, e.g. "tomo tawa linja li kama" for "... kama open";
  - unknown things answered as known;
  - a few known things declined.
- **Explanation (to be tested in step 2):**
  - The dopamine rule (ADR 0004) depresses the groups outside the label and lets the label's groups recover toward w0. So a KC keeps mostly its most recent association, like a palimpsest.
  - How often a key's KCs are overwritten depends on the number of associations per KC, which is the associations times the coding level. It does not depend on the KC count. This would explain why 256000 KCs helped little in 9b.
  - At 4 of 5 claws (10% of PNs active) the coding level is 0.046%, about 59 KCs per key at 128000 KCs.
  - END is the most frequent label (once per phrase), so worn-out keys read END. This is the same failure as in 9f probe 2, where it came from a denser code.

## Step 2: what limits the recall fly (2026-12-13)

`configs/phase10_sweep.yaml`, 2000 turns, seeds 20–22. Predictions, set before the run:

- **256000 KCs:** the coding level is the same, so little gain.
- **Fewer teaching repetitions** (`n_teach` 2 or 1 instead of 5): weaker overwrites, so older keys keep more of their weight. The confidence may fall.
- **A sparser code:** 7 claws with at least 5 active (`kc_theta` 850), and 512000 KCs to keep about 90 KCs per key. That is a 2.6× lower coding level, so it should help. 7 claws is within the EM range, 5.2 ± 1.6 (Zheng 2022, research notes).

Result (`results/20261213-223424_phase10_sweep_s0`; mean / worst seed; baseline = step 1's 2000 turns, 0.941):

| setting | all | known questions | unknown declined | s per job |
|---|---|---|---|---|
| baseline (128000 KCs, 5 claws, n_teach 5) | 0.941 / 0.931 | 0.921 | 0.762 | ~510 |
| 256000 KCs | 0.945 / 0.936 | 0.928 | 0.748 | ~1200 |
| n_teach 2 | 0.834 / 0.821 | 0.572 | 0.972 | ~350 |
| n_teach 1 | 0.656 / 0.652 | 0.140 | 1.000 | ~200 |
| **7 claws, ≥ 5 active, 512000 KCs** | **1.000 / 0.999** | **0.999 / 0.998** | **1.000** | ~2800 |
| same, n_teach 2 | 0.767 / 0.749 | 0.393 | 1.000 | ~1000 |

- **More KCs at the same coding level do not help** (as predicted).
- **The sparser code fixes the loss at ~600 facts:** every question form ≥ 0.993 on every seed, and every unknown declined (as predicted).
- **Fewer teaching repetitions hurt (prediction wrong).** Known questions fall to 0.57 (n_teach 2) and 0.14 (n_teach 1), while unknowns are still declined. One or two teachings leave the label's margin too small for the 0.5 threshold. Overwriting is not the only cost; the confidence is.
- **Open:** is the gain the sparser code, or 512000 KCs alone? The 5-claw 512000 control is in step 3.

## Step 3: control and the new limit (2026-12-14)

`configs/phase10_limit.yaml`, `results/20261213-232409_phase10_limit_s0`, seeds 20–22. Predictions: the 512000-KC 5-claw control gains nothing; the 7-claw memory has a limit somewhere above 600 facts.

| setting | turns (≈ facts) | all | known questions | unknown declined | s per job |
|---|---|---|---|---|---|
| 5 claws, 128000 KCs (step 1) | 2000 (600) | 0.941 / 0.931 | 0.921 | 0.762 | ~510 |
| 5 claws, 512000 KCs (control) | 2000 (600) | 0.949 / 0.940 | 0.932 / 0.921 | 0.758 / 0.702 | ~3600 |
| 7 claws, 512000 KCs (step 2) | 2000 (600) | 1.000 / 0.999 | 0.999 / 0.998 | 1.000 | ~2800 |
| 7 claws, 512000 KCs | 4000 (1200) | 0.986 / 0.980 | 0.981 / 0.978 | 0.953 / 0.921 | ~6500 |

- **Control (as predicted):** 4× the KCs at the 5-claw coding level gain almost nothing (0.941 → 0.949). The step-2 gain comes from the **sparser code**, not the KC count.
- **New limit:** at ~1200 facts the 7-claw memory starts to lose.
  - Known questions are 0.981. The worst forms are `prep` 0.928 and `pmod` 0.940 (worst seed).
  - Unknown declined is 0.953 (worst 0.921).
  - The failures are the same as before: phrases cut short by an early END ("ni li lili" for "ni li lili mute"), and some unknowns answered.
  - So the sparser code moves the limit from between 300 and 600 facts to between 600 and 1200, at 4× the KCs and about 13× the run time.

## Options for the remaining steps (after step 3)

1. **Sparser codes with more KCs:** the classic lever (Lin et al. 2014, research notes). Costs memory and run time.
2. **Several memory flies**, keys split by a fixed rule. This is new glue (CLAUDE.md principle 2), so try a fly for the routing first (user's standing request).
3. **Active forgetting:** a decay of old weights toward w0, after Shuai 2010 and Berry 2012 (not yet read in full). It does not raise capacity. It turns false answers into "mi sona ala", which matters most for unknown things.
4. **A separate familiarity readout** for declining unknown keys (proposed in 9f). This is a design change and would need its own controls.

## Gate (approved by the user 2026-12-14, set before the run)

- **Run:** `configs/phase10_gate.yaml`, new test seeds 50–59, 2000-turn conversations (~600 facts).
- **Memory:** 7 claws, at least 5 active (`kc_theta` 850), 512000 KCs; otherwise the 9b agent.
- **Pass** when all of these hold:
  - every question form ≥ 0.97 on every seed;
  - unknown things declined ≥ 0.97 on every seed;
  - the memory and binder no-KC controls ≤ 0.5 on **questions only** (known and unknown together), on every seed.
- **Why questions only for the controls:** statements and social turns do not use the memory, which is why the strict all-turn reading failed in Phase 9. This is decided now, before the run.
- **Also reported:** the controls on all turns, and the 5-claw 512000-KC memory as a coding-level control.

## Gate result (2026-12-14): **passed**

`results/20261214-185225_phase10_gate_s0`, test seeds 50–59, ~600 facts per conversation. Mean / worst seed:

| setting | all turns | known questions | unknown declined | questions only (gate metric for controls) |
|---|---|---|---|---|
| **fly (7 claws, 512000 KCs)** | **1.000 / 0.999** | **1.000 / 0.997** | **1.000 / 1.000** | 0.999 min |
| binder_no_kc | 0.698 / 0.683 | 0.467 | 0.199 | **max 0.448** |
| memory_no_kc | 0.598 / 0.581 | 0.292 | 0.000 | **max 0.258** |
| c5_m512 (5 claws, 512000 KCs) | 0.949 / 0.929 | 0.937 / 0.904 | 0.759 / 0.662 | 0.863 min |

- **Every criterion is met.**
  - Every question form is ≥ 0.97 on every seed.
  - The closest is `pmod` (predicate-modifier questions) at 0.971 on one seed, a thin margin. Every other form is ≥ 0.994.
  - Unknown things are declined 1.000 on every seed. Replies are 1.000 grammatical.
- **Controls on questions only:** the binder no-KC control is at most 0.448 and the memory no-KC control at most 0.258, both ≤ 0.5. On all turns (reported, as decided) they are 0.70 and 0.60.
- **The coding-level control reproduces the selection result on test seeds.** The old 5-claw code at the same 512000 KCs gives 0.949, and on every seed some question form falls below 0.97.
- **Conclusion:** at ~600 facts the capacity gain comes from the sparser KC code. Both KC layers (binder and memory) are needed for the questions.
- **Cost:** a fly job takes about 45 min (rate model), against about 8 min for the Phase 9 memory.
- **Limits:**
  - rate model and synthetic wiring only;
  - at ~1200 facts the same memory falls to 0.986 (step 3, selection seeds);
  - the spiking memory (9f) is not addressed.

## After the gate: the three options in order (user, 2026-12-14: "all of them, in order")

All three are screened on the Phase 9 memory (5 claws) at 2000 turns (~600 facts), selection seeds 20–22. At that load one 128000-KC fly gives 0.941 (known 0.921, unknown declined 0.762). Mean / worst seed.

### Option 1: several memory flies (2026-12-15)

`configs/phase10_split.yaml`, `results/20261215-090855_phase10_split_s0`.
- **Glue:** keys are split by a fixed rule. The 300 PNs are cut into N blocks, and a key goes to the fly whose block has the most active PNs.
- **Prediction:** splitting cuts the associations per KC by N, as a sparser code does.

| memory | total KCs | all | known | unknown declined | s per job |
|---|---|---|---|---|---|
| 1 × 128000 (Phase 9) | 128000 | 0.941 / 0.931 | 0.921 | 0.762 | ~510 |
| 2 × 64000 | 128000 | 0.984 / 0.982 | 0.974 | 0.953 | ~300 |
| **4 × 32000** | **128000** | **0.995 / 0.995** | 0.988 | 0.992 | **~190** |
| **4 × 128000** | 512000 | **1.000 / 0.999** | 0.999 | 1.000 | ~560 |

- **As predicted:** at the same total KC count, splitting raises 0.941 to 0.995, and it runs faster.
- 4 × 128000 matches the sparse 7-claw memory (1.000) at a fifth of its run time.
- The splitting rule is new glue.

**Option 1b, a router fly instead of the rule** (the user's standing request), `configs/phase10_router.yaml`:
- **Setup:** at tell time the rule picks the memory fly, and a router fly is taught that choice (one MBON group per memory fly). At ask time only the router fly picks.
- **Run 1** (`results/20261215-091945_phase10_router_s0`), 128000-KC router with 4 × 32000 memory flies: **0.957 / 0.952**. Known questions fall to 0.893; unknown declined is 1.000.
  - The router has to learn every key too, so it overloads like the single memory did. Old keys get no confident route and are declined.
- **Run 2** (`results/20261215-093811_phase10_router_s0`), a sparse 7-claw 512000-KC router: **0.995 / 0.993**, known 0.986, unknown declined 1.000. This equals rule routing.
  - The rule still teaches the router.
  - The router costs as much as the sparse memory it was meant to spare (~35 min per job).
- **Run 3** (`results/20261215-101539_phase10_router_s0`), the router's no-KC control: **0.602**, with known questions at 0.041 (unknowns are declined, 0.998).
  - I expected the opposite, since the rule is a linear function of the PNs. But without its KC layer the router cannot hold the key → fly map under the dopamine rule.
  - **So the router fly needs its KC layer, and it is a fly replacement of the routing glue that passes its control** (at ~600 facts, selection seeds).

### Option 2: active forgetting (2026-12-15)

`configs/phase10_forget.yaml`, `results/20261215-091945_phase10_forget_s0`.
- **Rule:** after each told phrase, every memory KC→MBON weight relaxes a fraction `forget` toward w0.
- **Prediction:** unknown declined goes up; known questions about old facts go down.

| forget | all | known | unknown declined |
|---|---|---|---|
| 0 (Phase 9) | 0.941 | 0.921 | 0.762 |
| 1e-4 | 0.948 / 0.936 | 0.907 | 0.854 |
| 3e-4 | 0.921 / 0.918 | 0.801 | 0.992 |
| 1e-3 | 0.802 / 0.798 | 0.523 | 1.000 |

- **As predicted:** forgetting turns wrong answers about unknown things into "mi sona ala", and loses old facts.
- **It does not raise capacity:** the all-turn score is no better at any rate.
- It would suit a bot that is meant to remember only recent facts. The corpus asks about every fact told, so it is not a path to the gate metric.

### Option 3: a familiarity fly (2026-12-15)

`configs/phase10_familiarity.yaml`, `results/20261215-093811_phase10_familiarity_s0`.
- **Basis:** MBON-α'3, Hattori 2017 (research notes).
- **Setup:** telling a phrase depresses the familiarity fly's "novel" group at the root key's KCs. Asking, a root key it does not find familiar is declined before the memory is read.
- **Memory:** the Phase 9 memory (1 × 128000 KCs, 5 claws).

| familiarity fly | all | known | unknown declined |
|---|---|---|---|
| none (Phase 9) | 0.941 | 0.921 | 0.762 |
| 5 claws, 128000 KCs, threshold 0.5 | 0.952 / 0.944 | 0.921 | 0.881 / 0.854 |
| 7 claws, 512000 KCs, threshold 0.5 | 0.969 / 0.959 | 0.921 | 0.998 / 0.994 |
| **7 claws, 512000 KCs, threshold 0.7** | **0.970 / 0.961** | 0.921 | **1.000 / 1.000** |

- **As predicted:** known questions do not change, and a sparse familiarity fly declines every unknown.
- **Partly against the prediction:** the 5-claw fly still separates a little (0.881), where I expected none.
- **What it fixes and what it does not:** it fixes the unknown-answered errors, not the cut-short phrases. Combined with a memory that holds its phrases (option 1 or the sparse code), it covers the second failure mode.

### Option 1 at ~1200 facts (2026-12-15)

`configs/phase10_split1200.yaml`, `results/20261215-101539_phase10_split1200_s0`, 4000 turns, rule routing, 5 claws. The single sparse 7-claw 512000-KC memory gives 0.986 here (step 3).

| memory | total KCs | all | known | unknown declined | forms below 0.97 (worst seed) | s per job |
|---|---|---|---|---|---|---|
| 4 × 128000 | 512000 | 0.990 / 0.987 | 0.987 | 0.978 / 0.972 | prep, subj, yn_unknown, … | ~900 |
| 8 × 64000 | 512000 | 0.998 / 0.996 | 0.996 | 0.999 | pmod 0.967 | ~520 |
| **8 × 128000** | 1024000 | **0.999 / 0.997** | **0.998** | **1.000** | none | ~900 |

- **As predicted:** the load per KC scales with facts per fly. 4 × 128000 at 1200 facts looks like 2 × 64000 at 600 (0.984 vs 0.990), and 8-way splits are near 1.000.
- **The split memory beats the sparse single memory** at the same 512000 KCs (0.998 vs 0.986), in a fifth of the time.

**Router fly at ~1200 facts** (`configs/phase10_router1200.yaml`, `results/20261215-103123_phase10_router1200_s0`):
- **Setup:** the sparse 7-claw 512000-KC router over 8 × 128000 memory flies.
- **Result:** **0.998 / 0.997**, known 0.996, unknown declined 1.000. Every form is ≥ 0.97 on every seed. Rule routing gives 0.999.
- **Cost:** ~63 min per job.
- **So the router fly holds ~1200 facts' routes.** It can replace the splitting rule; the rule still acts as its teacher.

## Gate 2 (approved by the user 2026-12-15, set before the run)

- **Run:** `configs/phase10_gate1200.yaml`, test seeds 60–69, 4000-turn conversations (~1200 facts).
- **Memory:** 8 memory flies × 128000 KCs (5 claws). The rule splits keys at tell time and teaches a sparse router fly (7 claws, 512000 KCs). Only the router picks the memory fly at ask time.
- **Pass** when all of these hold:
  - every question form ≥ 0.97 on every seed;
  - unknown declined ≥ 0.97 on every seed;
  - the memory, binder and router no-KC controls ≤ 0.5 on questions only (known + unknown), on every seed.
- **Also reported:** the controls on all turns; rule routing without the router fly; the single sparse 7-claw 512000-KC memory.

## Gate 2 result (2026-12-15): **not passed** (one form on one seed: 0.966)

`results/20261215-182611_phase10_gate1200_s0`, test seeds 60–69, ~1200 facts. Mean / worst seed:

| setting | all turns | known questions (min) | unknown declined (min) | questions only (gate metric for controls) | lowest form on any seed | s per job |
|---|---|---|---|---|---|---|
| **fly (8 × 128000 memory flies + router fly)** | **0.999 / 0.996** | 0.992 | 1.000 | 0.993–0.999 | **pmod 0.966 (seed 66, 57/59)** | ~4300 |
| rule routing (no router fly) | 0.999 / 0.995 | 0.993 | 0.993 | 0.993–1.000 | pmod 0.966 (seed 66) | ~980 |
| single sparse 7-claw 512000 memory | 0.983 / 0.963 | 0.954 | 0.881 | 0.945–0.983 | 0.895 | ~4600 |
| memory_no_kc | 0.582 / 0.568 | | | **max 0.253** | | |
| binder_no_kc | 0.682 / 0.665 | | | **max 0.442** | | |
| router_no_kc | 0.577 / 0.564 | 0.036 | | **max 0.227** | | |

- **Verdict:** every criterion is met except one.
  - On seed 66 the predicate-modifier questions (`pmod`, e.g. "sina pilin seme?") score 0.966: 57 of 59 right, against the 0.97 mark.
  - Every other form on every seed is ≥ 0.97. Unknown declined is 1.000 on every seed.
  - **So the gate is not passed.** The margin is two questions.
- **The router fly is not the cause:** rule routing misses the same form on the same seed (0.966).
- **The pmod margin was already thin in gate 1:** 0.971 on one seed at ~600 facts.
- **Controls:** all three no-KC controls are ≤ 0.5 on questions (0.25, 0.44, 0.23). The router fly needs its KC layer: without it, known questions are 0.036.
- **Against the single sparse memory:** the split memory with the router fly scores 0.999 vs 0.983, and unknown declined 1.000 vs 0.881, at the same run time.
- **Next:** for the user to decide (CLAUDE.md: report a gate failure, do not change the goal quietly).

## Why `pmod` missed gate 2 (2026-12-16; the user chose to look into it)

Diagnosis only; no setting is chosen from the test seed. Scripts:
- `scripts/pmod_trace.py`: the per-step recall trace of every pmod question;
- `scripts/key_age.py`: the age of the key each known question asks, via the oracle.

1. **On selection seeds 20–24 (~1200 facts, rule routing) pmod is fine.**
   - All 388 pmod questions are right.
   - Known answers' lowest step confidence is ≥ 0.669; unknown pmod questions are ≤ 0.33.
   - The threshold of 0.5 separates them cleanly.
2. **The two errors on test seed 66** (rule routing; the router run misses the same form) are ordinary capacity errors:
   - **"ni li pali seme?"** (want "pali pini sina"): the root key reads END with confidence 0.757.
     - The fact was told at turn 547 and asked at turn 3636.
     - Its later negated retellings refresh its other keys, but a negated fact stores no pmod key.
     - The old key wore out into the frequent END label, the failure seen in step 1.
   - **"mi mije seme?"** (want "lili taso ona"): "lili" 0.684, then **"telo"** instead of "taso" 0.632, then END 0.256, so declined.
     - A wrong word mid-chain, from interference.
3. **pmod questions are not older than the others** (seeds 20–24). Median age of the asked key:
   - pmod 476 turns;
   - yn 546, prep 540, ctx 608, subj 382, obj 390;
   - pred 46 (its key is overwritten by every new fact about the subject).
   - So the age hypothesis is rejected.
4. **pmod's error rate is the same as the other forms'.** Gate 2, fly, pooled over 10 seeds:
   - pmod 3/640 = 0.47%;
   - yn 28/5427 = 0.52%;
   - all known forms 41/16700 = 0.25% (rule routing: 22/16700 = 0.13%).
   - At gate 1 (~600 facts), 3 errors in 8390.
5. **Why pmod is the form that fails: it has few questions per seed.** pmod has ~60 questions per seed, yn ~550, ctx ~21.
   - At a per-question error rate p, P(some seed of 10 has the form below 0.97):

     | questions per seed | p = 0.1% | p = 0.2% | p = 0.4% |
     |---|---|---|---|
     | 10 | 0.10 | 0.18 | 0.33 |
     | 30 | 0.26 | 0.45 | 0.70 |
     | 60 | 0.02 | 0.06 | 0.22 |
     | ≥ 160 | ~0 | ~0 | ~0.005 |

   - So the per-form criterion is decided by the rarest forms (ctx, pmod). ctx had no errors here by chance.

**Conclusion:**
- There is no pmod-specific defect.
- At ~1200 facts the memory makes capacity errors on ~0.25% of known questions (router fly) or ~0.13% (rule), spread over all forms. The rare forms decide the per-form criterion.
- **Ways forward (user decision):**
  - (a) lower the error rate, e.g. more memory flies, chosen on selection seeds and re-gated on new test seeds;
  - (b) change the criterion, e.g. a pooled error rate, or per form only where it has enough questions. This is a change of evaluation criterion.
