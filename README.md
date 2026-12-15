# ChatFLY

**Teaching a simulated fly brain to hold a conversation.**

ChatFLY models the fruit fly's **mushroom body** (its learning and memory centre) as a network of spiking or rate neurons. It teaches that network small languages, and step by step builds a chatbot whose grammar, memory and words come from these simulated circuits rather than from a language model.

> **"The fly" is a digital fly**: a computational model built from fly anatomy (synthetic wiring matched to the real statistics, and the FlyWire connectome in Phase 3). This project does not claim communication with a living fly.

**Where it is now (2026-12-16):** a Toki Pona chatbot made of five cooperating model flies (plus a fixed binder layer) answers questions about real sentences from Tatoeba. In 300-turn conversations its replies are exactly right on every test seed (Phase 9). Phase 10 studies **how much the fly can remember**. A sparser Kenyon-cell code raised the memory from ~300 to ~600 facts without loss and passed the gate on new test seeds (1.000, with the KC-layer controls failing as they should). Splitting the memory over 8 flies, routed by a router fly, holds ~1200 facts at 0.999 on new test seeds, but that gate was **not passed**: one question form scored 0.966 (57/59) on one seed, against a 0.97 mark.

---

## Contents

- [The idea in three steps](#the-idea-in-three-steps)
- [How the chatbot is built](#how-the-chatbot-is-built)
- [Progress at a glance](#progress-at-a-glance)
- [What the evidence supports, and what it does not](#what-the-evidence-supports-and-what-it-does-not)
- [Try it](#try-it)
- [Repository map](#repository-map)
- [Documents](#documents)

## The idea in three steps

1. **One fly can only say "approach" or "avoid".**
   - In the mushroom body, odors activate ~150 projection neurons (PNs).
   - These fan out to ~2000 Kenyon cells (KCs), of which only a small fraction fire. This is a sparse code, kept sparse by the APL neuron's inhibition.
   - The KCs drive a small set of output neurons (MBONs).
   - Dopamine neurons (DANs) teach by weakening KC→MBON synapses. That is the whole learning rule.
2. **A feedback loop turns it into a state machine.**
   - The fly's output is fed back as a "state" token alongside the next input.
   - The fly learns (state, input) → next state by the same dopamine rule.
   - The first test was **parity**: is the number of A's even?
3. **Many flies in series make a language system.**
   - Each part of a conversation is its own fly: parsing the grammar, recognising the dialogue act, remembering facts, choosing the next word.
   - The flies talk to each other through fixed, unlearned odor codes.
   - Every designer-written rule ("glue") is named, and where possible replaced by a fly.

The core assumption is that the sparse KC code represents **conjunctions** (this state *and* this input). That assumption is tested, not taken for granted: every major result has controls in which the KC layer is removed, the wiring is shuffled or the teacher is shuffled ([docs/03-validation.md](docs/03-validation.md)).

## How the chatbot is built

```mermaid
flowchart LR
    U([user types Toki Pona]) --> G[grammar fly<br/>parses word by word]
    G --> A[act fly<br/>statement? question? greeting?]
    A --> P[plan fly<br/>what kind of reply]
    G --> B[binder<br/>fixed KC layer: phrase → key odor]
    B --> M[(recall fly<br/>key → answer, word by word)]
    P --> S[speaker fly<br/>says the reply word by word]
    M --> S
    S --> R([reply])
```

Every box is a mushroom-body model (PNs → KCs → MBONs, learning by dopamine). The binder is a KC layer that is never taught. It chains phrases into memory keys two at a time.

The rest is listed as glue in [ADR 0014](docs/decisions/0014-phase9-toki-pona-chatbot.md):
- reading slots from the grammar states;
- the *mi/sina* swap;
- which keys a fact is stored under;
- the confidence threshold.

## Progress at a glance

| phase | question | result |
|---|---|---|
| 0 | Can we simulate a mushroom body in rate and spiking (Brian2) models with one interface? | done |
| 1 | Does it learn, extinguish and reverse odor associations? | **pass** |
| 2 | Can a feedback loop learn a state machine (parity)? | **pass** after a user-approved learning-rule fix. Spiking: 0 errors in ~16,000 loop steps |
| 3 | Does it work on the real FlyWire wiring? | **near-pass**. No evidence that the real wiring helps more than random wiring |
| 4 | Do bigger tasks need several flies? | **no**. The gain came from input-routed readouts (designer glue), not from more mushroom bodies |
| 5 | A natural-language chat layer over the parity fly | **near-pass**. No silent parser errors |
| 6 | Zumi, a 10-word language; the fly tracks its place on a ring | **pass**: 1,115/1,115 questions right, rate and spiking |
| 6+ | Zumi 2: the fly learns facts during the conversation | **pass** up to 80 things (rate), 40 (spiking). Without the KC layer: fails at 40 |
| 7 | The fly speaks its own replies, word by word | replies 98.8% exact (GRU baseline 76%), but the "GPT-2 level" gate was **not passed** |
| 8 | A subset of Toki Pona (112 words), eight flies | **pass**: 300-turn conversations, 0.997 exact replies |
| 9 | A Toki Pona chatbot over **real** sentences (Tatoeba) | the fly scores **1.000** on test seeds. Two no-KC controls stay above 0.5 on all turns, so the 9b/9d gates are **not passed** (strict reading). Spiking (9f): only 0.667, closed as a report |
| 10 | How many facts can the memory hold? | **gate passed** at ~600 facts with a sparser KC code (1.000 on test seeds); ~1200 facts: 8 memory flies + a router fly score 0.999 on test seeds, but the gate is **not passed** (one form 0.966 on one seed). See below |

### Phase 10 (ADR 0015)

Selection seeds 20–22:

| memory fly | ~100 facts | ~300 facts | ~600 facts | ~1200 facts |
|---|---|---|---|---|
| 128000 KCs, 5 claws (the Phase 9 memory) | 1.000 | 0.995 | 0.941 | |
| same with a perfect binder | 1.000 | 0.998 | 0.949 | |
| 512000 KCs, 5 claws (more KCs, same coding level) | | | 0.949 | |
| **512000 KCs, 7 claws, ≥ 5 active (sparser code)** | | | **1.000** | 0.986 |
| 4 flies × 32000 KCs, keys split by a rule (same 128000 KCs) | | | 0.995 | |
| **8 flies × 128000 KCs, routed by a router fly** | | | | **0.998** |

- **What limits the memory:** the recall fly, not the binder.
- **Why:** each KC keeps mostly its latest association. What matters is how many associations each KC carries:
  - adding KCs does not change that;
  - a sparser code does (fewer KCs per key);
  - so does splitting the keys over several flies (fewer associations per fly).
- **Gate at ~600 facts (test seeds 50–59): passed.**
  - The sparse memory scores 1.000 (worst seed 0.999), and unknown things are declined 1.000.
  - Without the binder's or the memory's KC layer, questions are answered at most 0.45 and 0.26.
  - The old code at the same 512000 KCs scores 0.949.
- **After that gate** (selection seeds), all three planned options were tried:
  - **Several memory flies:** 8 × 128000 KCs hold ~1200 facts at 0.999. Which fly gets a key is a fixed rule (glue).
  - **A router fly** learns that choice and replaces the rule at question time (0.998). It needs its own KC layer: without it, 0.60.
  - **Active forgetting** only trades old facts for declined unknowns. It is no capacity gain.
  - **A familiarity fly** (after the novelty compartment α'3) declines every unknown thing (0.762 → 1.000).
- **Gate at ~1200 facts (test seeds 60–69): not passed, by two questions.**
  - Overall 0.999 (worst seed 0.996), and every unknown is declined.
  - The no-KC controls answer questions at most 0.44.
  - But predicate-modifier questions score 0.966 (57/59) on one seed, below the 0.97 mark.

Full details, numbers and run IDs: [docs/progress-summary.md](docs/progress-summary.md).

## What the evidence supports, and what it does not

**Supported**
- A mushroom-body loop learns small finite-state machines (parity, a three-place ring), in rate and spiking models, with controls at chance.
- One-shot memory in KC→MBON synapses can be used in conversation, and the KC layer is needed for it (controls fail without it).
- A system of flies can hold a Toki Pona conversation about real sentences, with every reply word chosen by a fly.
- Memory capacity is set by the KC coding level, not the KC count (Phase 10).

**Not supported (yet)**
- **The real connectome is not shown to help:** FlyWire wiring works about as well as random wiring.
- **The spiking chatbot does not work yet:** spike noise breaks chained keys, and dense spiking codes limit memory.
- **Designer glue remains** (routing rules, thresholds, teaching schedules). It is listed in every ADR.
- **No general language ability:** small grammars, and answers only from what the fly was told.

## Try it

```bash
pip install -e ".[dev]"            # Python 3.13+; add ".[sim]" for the Brian2 spiking simulator
pytest                              # tests
python -m chatfly.run configs/<name>.yaml     # run an experiment; results in results/<run_id>/
```

**Talk to the Phase 9 chatbot** (rate model). It needs the Tatoeba export described in [data/README.md](data/README.md).

```bash
python -m chatfly.toki_bot configs/phase9e_demo.yaml    # terminal
python -m chatfly.web configs/phase9e_demo.yaml         # browser: http://127.0.0.1:8000
```

**Earlier demos:**
- [Zumi demo in the browser](https://claude.ai/artifact/5aDVbagQmhxcNkvmW1fdKt)
- [Zumi guidebook](https://claude.ai/artifact/LxR9CQSG3n6uf4cUb8EduG)
- The Phase 6–8 code is at commit `989abfb`.

## Repository map

| path | what |
|---|---|
| `src/chatfly/sim.py` | the mushroom-body simulators (rate and Brian2 spiking) and the dopamine learning rule |
| `src/chatfly/connectome.py` | FlyWire wiring loader (Phase 3) |
| `src/chatfly/fsm.py`, `parity.py`, `conditioning.py` | Phases 1–4: conditioning, loops, transition tables |
| `src/chatfly/toki.py` | Phase 9 core: Toki Pona grammar, odors, `Fly`, `Binder`, `Recall` |
| `src/chatfly/toki_bot.py` | the chatbot, the conversation corpus, the experiments of Phases 9–10 |
| `src/chatfly/chat.py`, `web.py` | terminal and web chat front ends |
| `configs/` | every experiment's settings (no magic numbers in code) |
| `results/<run_id>/` | each run's config, seed, commit hash, log and metrics |
| `docs/` | vision, architecture, roadmap, validation, research notes, ADRs |

## Documents

| document | contents |
|---|---|
| [docs/progress-summary.md](docs/progress-summary.md) | **start here:** every phase's result and what it does and does not show |
| [docs/00-vision.md](docs/00-vision.md) | goals, scope, honest framing |
| [docs/01-architecture.md](docs/01-architecture.md) | pipeline, token and loop specification |
| [docs/02-roadmap.md](docs/02-roadmap.md) | phases and their acceptance criteria (gates) |
| [docs/03-validation.md](docs/03-validation.md) | controls, ablations, metrics |
| [docs/04-research-notes.md](docs/04-research-notes.md) | literature and parameters, with sources |
| [docs/decisions/](docs/decisions/) | architecture decision records (ADR 0001–0015) |
| [docs/notes/](docs/notes/) | per-phase gate reports (Phases 0–8) |
| [CLAUDE.md](CLAUDE.md) | the project's working rules (also used by Claude Code sessions) |

## Principles

- Structure must be shown to do the work: every result has controls.
- Negative results are reported, not hidden. Gates are set before test-seed runs.
- External data is never committed. See [data/README.md](data/README.md) for downloads and licenses.
