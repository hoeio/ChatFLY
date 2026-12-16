# ChatFLY: progress summary (updated 2026-12-16)

"The fly" is a digital fly: a computational model of the fly mushroom body (MB), not a living
fly. Every number below is from held-out test seeds unless noted. The details are in
`docs/notes/` and `docs/decisions/`.

## What was built

| | what | verdict |
|---|---|---|
| Phase 0 | foundations: synthetic MB (150 PNs → 2000 KCs, APL, MBONs), rate and spiking (Brian2) models with one interface | done |
| Phase 1 | associative conditioning: learning, extinction, reversal | **Gate A pass** (both models) |
| Phase 2 | feedback loop = state-transition table; parity of a sequence | **Gate B pass** after a user-approved rule fix (graded eligibility). Spiking: 0 errors in ~16,000 loop steps |
| Phase 3 | real FlyWire wiring | **near-pass**, accepted by the user. Rate 10/10 seeds; spiking 9/10 ≥ 0.99. No evidence that the real PN→KC or APL structure helps |
| Phase 4 | capacity; several flies | **Gate D: NO.** One fly fails tables with conflicting majorities. Routing solves them, but routing is designer glue, not multiple mushroom bodies |
| Phase 5 | chat layer over the parity fly | **near-pass**, accepted by the user. No silent parser errors; spiking ≥ 0.99 on 8/10 seeds |
| Phase 6 | Zumi, a 10-word language; the fly tracks its place on a ring of three places | **pass** on new test seeds. 1,115/1,115 questions right per model; shuffled teacher at chance |
| Zumi 2 | talk about anything: the fly learns facts during the conversation | **pass** up to 80 things (rate) and 40 (spiking). Without the KC layer the same rule fails at 40 |
| Phase 7 | the fly says its own Zumi replies, word by word ("GPT-2 level in Zumi") | 7a pass; **7b–7f gates not passed**. Closed by the user. Results below |
| Phase 8 | a subset of Toki Pona (112 content words): eight flies hold a whole conversation | **pass** (8h-4), closed by the user. Hypotheses H1–H6 supported. Results below |
| Phase 9 | a Toki Pona chatbot over real sentences (Tatoeba) | 9a, 9c passed; 9b, 9d: the fly scores 1.000 on test seeds but the memory/binder no-KC controls stay above 0.5 on all turns, so **gates not passed** (strict reading, user decision 2026-12-09) |
| Phase 10 | memory capacity: how many facts the chatbot's memory holds (ADR 0015) | **gate passed** at ~600 facts (2026-12-14, test seeds: sparse KC code 1.000). After it (selection seeds): splitting the memory over 8 flies holds **~1200 facts at 0.999**, and a **router fly** (needs its KC layer) can replace the splitting rule (0.998). Forgetting does not raise capacity; a familiarity fly declines unknowns (0.762 → 1.000). **Gate at ~1200 facts (test seeds 60–69): not passed by two questions**: 0.999 overall, unknowns 1.000, controls ≤ 0.44 on questions, but `pmod` 0.966 (57/59) on one seed. Details below |

## Phase 9 status

Goal (ADR 0014, accepted by the user 2026-11-23): a Toki Pona chatbot made of flies that talks about any real Toki Pona sentence (Tatoeba, CC BY 2.0 FR). Rate model first; spiking is 9f.

| step | what | status |
|---|---|---|
| probes | grammar, memory without routing, phrase recall, speaker, end to end (selection seeds) | **done**: end to end 0.992 (min 0.987); spiking noise and capacity at 300 facts are open risks |
| 9a | core refactor; conversation corpus from real clauses; reference oracle | **passed** (2026-11-23): oracle 1.000 on all 10 corpus seeds; Phase 6–8 code removed |
| 9b | memory for every question form; capacity sweep | **fly passed, controls not**: every form 1.000 on test seeds 40–49; memory/binder no-KC controls 0.63/0.71 on all turns (> 0.5, strict reading); 300 facts 0.992 |
| 9c | dialogue acts and persona as flies | **passed**: act and plan tables 1.000 (seeds 30–39); no-KC act on utterances 0.023 |
| 9d | whole conversations, 300 turns, test seeds | **fly passed, controls not**: reply exact 1.000 on every seed (= ideal-hash ceiling); speaker/grammar no-KC ≤ 0.08; memory/binder no-KC max 0.66/0.75 on all turns (questions only: ≤ 0.55). ADR 0014 |
| 9e | chatbot demo (terminal, web) | built (`configs/phase9e_demo.yaml`) |
| 9f | spiking | probe 1 **negative**: chained keys drift in a Brian2 binder (the hash amplifies spike noise). Probe 2 (rate binder, spiking memory, 20 facts): best 0.667 vs rate 0.966. The spiking KC code is ~50× denser, so the frequent END label absorbs unknown keys. Capacity limits the spiking memory (ADR 0014). **Closed as a report** (2026-12-13; 9f had no gate); the capacity question moves to Phase 10 |

## Phase 10 status

Goal (agreed with the user 2026-12-08): find what limits the chained-key memory, and raise its capacity. Rate model, synthetic wiring, 2000-turn conversations ≈ 600 facts unless noted. Measurements on selection seeds 20–22 (mean / worst seed).

| step | what | result |
|---|---|---|
| 1 | baseline curve, fly binder vs a perfect binder | ~100 / 300 / 600 facts: 1.000 / 0.995 / **0.941**; perfect binder 0.949. **The recall fly is the limit, not the binder.** Unknown things declined falls to 0.76: worn-out keys read the frequent END label |
| 2 | what helps the recall fly | 256000 KCs: 0.945 (no gain); fewer teachings: 0.83 / 0.66 (worse; prediction wrong); **7 claws, ≥ 5 active, 512000 KCs: 1.000 / 0.999**, every unknown declined |
| 3 | control and the new limit | 512000 KCs at the 5-claw coding level: 0.949, so the gain is the **sparser code**, not the KC count. 7-claw memory at ~1200 facts: 0.986 / 0.980 (unknown declined 0.953): the new limit |
| gate | test seeds 50–59, ~600 facts, 7-claw 512000-KC memory | **passed.** Every question form ≥ 0.97 on every seed (lowest: `pmod` 0.971 on one seed; all others ≥ 0.994); unknown declined 1.000; questions only: binder no-KC max 0.448, memory no-KC max 0.258 (all turns 0.70 / 0.60, reported). Coding-level control (5 claws, 512000 KCs): 0.949, below 0.97 on some form on every seed. `results/20261214-185225_phase10_gate_s0` |
| 4 | option 1: several memory flies, keys split by a fixed rule (glue: the PN block with most active PNs) | ~600 facts: 4 × 32000 KCs **0.995** vs 1 × 128000 0.941 (same KC total, faster); 4 × 128000 1.000. ~1200 facts: 8 × 128000 **0.999** (every form ≥ 0.97), 8 × 64000 0.998, sparse single 512000 0.986 |
| 4b | a router fly instead of the splitting rule (taught by the rule at tell time) | 128000-KC router overloads (0.957); sparse 7-claw 512000-KC router **0.995** at ~600 facts and **0.998** at ~1200 (8 × 128000 memory); without its KC layer **0.602** (known 0.04): **the router fly needs its KC layer** |
| 5 | option 2: active forgetting (weights relax toward w0 after each told phrase) | trades known for declined: 1e-4 0.948, 3e-4 0.921, 1e-3 0.802 (unknown declined 0.85 → 1.00, known 0.91 → 0.52). **No capacity gain** |
| 6 | option 3: a familiarity fly (after MBON-α'3, Hattori 2017) declines unfamiliar keys | sparse 7-claw fly: unknown declined 0.762 → **1.000**, known unchanged (0.921); all 0.970. 5-claw 128000 fly 0.881. Fixes unknowns answered, not phrases cut short |
| gate 2 | ~1200 facts, test seeds 60–69, 8 × 128000 memory flies + router fly | **not passed (narrowly).** All 0.999 / 0.996; unknown declined 1.000; every form ≥ 0.97 except `pmod` 0.966 (57/59) on seed 66 (rule routing misses the same); no-KC controls on questions: memory 0.25, binder 0.44, router 0.23; single sparse memory 0.983. `results/20261215-182611_phase10_gate1200_s0` |
| why pmod | diagnosis (selection seeds; seed-66 errors traced) | **no pmod defect**: pmod's error rate equals the other forms' (0.47% vs yn 0.52%; all forms 0.25%). Its ~60 questions per seed make two errors fall below 0.97 by chance (P ≈ 0.06–0.22 over 10 seeds). The two errors are ordinary capacity errors (an old key worn into END; a wrong word mid-chain). Next: the user's decision |

Why the sparse code and splitting matter: the dopamine rule lets each KC keep mostly its latest association. Overwriting depends on how many associations each KC carries (associations × coding level), and the KC count does not change that. A sparser code lowers the coding level; splitting keys over several flies lowers the associations per fly. Splitting is cheaper: the same 0.999 at ~1200 facts in ~15 min per job, where the sparse single memory needs ~108 min for 0.986.

## Phase 7 in one table (7f, test seeds 70–74)

| | perplexity | exact reply | grammatical | memory under load (40 things) |
|---|---|---|---|---|
| **flies** | 1.46 | **0.988** | 0.999 | 0.952 (min 0.924) |
| without KC layer (memory) | | | | **0.549** |
| shuffled teachers | 2.77 | 0.667 | 0.999 | |
| GRU (best baseline) | **1.27** | 0.761 | 1.000 | |
| 8-gram | 1.32 | 0.765 | 1.000 | |

The fly's replies are sampled from its MBON rates. They are right far more often than the
baselines', which cannot remember across turns. As a probability model it is worse than a
GRU, and two seeds fall below 0.95 on memory under load.

## Phase 8 in one table (8h-4, test seeds 205–214, rate model, synthetic wiring)

The conversation is 300 turns: yes/no and object facts (with changes of mind), yes/no and "what"
questions, and subjects never mentioned. Eight flies: class, grammar, role, two routed memories
(yes/no, object), speaker, cue pointer.

| | exact reply, mean (min) |
|---|---|
| **flies** | **0.997 (0.986)** |
| memories without KC layer | 0.480 |
| speaker without KC layer | 0.000 |
| cue pointer without KC layer | 0.167 |
| role fly without KC layer | 0.997 (a lookup: KC layer not needed) |

What made it work:
- **A compact output code:** each word is 2 of 20 MBON groups, which says 112 words as well as one group per word.
- **Sparse KC codes:** 16000 KCs, all five claws needed.
- **Teaching schedules:** rare contexts taught as often as the majority, and **rehearsal**, i.e. re-teaching what the fly gets wrong, which repaired every single-context failure seen.

## What the evidence supports

1. **A mushroom-body loop learns small finite-state machines.** Parity and the three-place
   ring are learned, in rate and spiking models, with controls at chance (Phases 2, 6).
2. **One-shot memory in the KC→MBON synapses, used in conversation.** The KC layer is needed,
   and controls show it: without it, memory fails at 40 things (Zumi 2) and under load in
   Phase 7 (0.55 vs 0.95).
3. **A system of flies can hold a Zumi conversation in its own words.** Grammar, content and
   every reply word come from flies (Phase 7).
4. **Memory capacity is set by the load per KC (coding level × associations per fly), not the KC count** (Phase 10 gate, test seeds: the sparser code 1.000 vs 0.949 for the old code at the same 512000 KCs; no-KC controls ≤ 0.45 on questions).
5. **The same approach scales to a Toki Pona subset.** About five times Zumi's vocabulary,
   noun phrases with a modifier, and objects. KC conjunctions keep phrases apart (8c: 0.990, no KC
   layer 0.500). A 2-of-20 MBON code fits the real fly's 35 MBON types (Phase 8).

## What it does not support

- **The real connectome is not shown to help.** On FlyWire wiring, parity works about as well
  as on random wiring (Phase 3).
- **Capacity comes from routing.** Bigger tasks needed input-selected readouts, and the same
  router without a KC layer also works for grammar (Phases 4, 7c). That is designer glue.
- **No general language ability.** Zumi has 20+ words and a regular grammar; replies need cue
  lists, pronoun resolution and a sharp decoder (temperature 0.1) from the interface.
- **Not GPT-2 level** by the agreed criteria: perplexity is above a small GRU's.
- **Routing is still needed in Phase 8.** Three tries to replace the memories' predicate routing
  with a KC conjunction failed (8d-2, 8e-2, 8i). Without routing, known facts and unknown subjects
  cannot both be right.
- **Phase 8 is rate model on synthetic wiring only.**

## Glue that remains (designer rules, not learned)

- the parser and the routing of each question to a fly;
- input-selected readouts (grammar, comparator);
- the speaker's split between the first word and later words;
- the cue lists and their pointer;
- pronoun resolution;
- absorbing "lost" and "dead" states;
- the sampling temperature.

In Phase 8:
- **Replaced by flies:**
  - the cue pointer (its KC layer is needed);
  - word classes and roles (lookups: KC layer not needed).
- **Still glue:**
  - tokenizing;
  - predicate routing;
  - the memories' confidence thresholds and reply plan. A speaker deciding from the memory's odor works on most seeds (8g-2) but not reliably on all (8h-2, 8h-3);
  - teaching schedules.

In Phase 10:
- **New glue:** the rule that splits keys over memory flies. At question time a router fly that needs its KC layer replaces it, but at telling time the rule still teaches the router.

## Try it

- The Phase 9 chatbot (rate model; needs the Tatoeba export, `data/README.md`): `python -m chatfly.toki_bot configs/phase9e_demo.yaml` (terminal) or `python -m chatfly.web configs/phase9e_demo.yaml` (http://127.0.0.1:8000).
- Published demo (rate model in the browser; the fly speaks Zumi 3): https://claude.ai/artifact/5aDVbagQmhxcNkvmW1fdKt
- Guidebook: https://claude.ai/artifact/LxR9CQSG3n6uf4cUb8EduG (also `docs/zumi-guide.md`)
- Local demos of Phases 6–8 (removed in Phase 9): check out commit `989abfb`, then e.g. `python -m chatfly.web configs/phase8h4_chat.yaml`.

## Open directions (not started)

- **Phase 10, ~1200 facts:** the gate with 8 memory flies and a router fly was not passed by two `pmod` questions on one seed (above); the next step is the user's decision. After it: the familiarity fly in the full system, more facts, and the spiking memory with split flies (9f's limit was capacity).

- Calibrated speaker outputs, so that perplexity can compete without a sharp decoder.
- Removing glue: learned routing (three failed tries in Phase 8), a reliable reply decision without thresholds.
- A spiking version of Phase 7 or Phase 8, and Phase 8 on FlyWire wiring.
- A task where the real connectome could matter (Phase 3 found none so far).
