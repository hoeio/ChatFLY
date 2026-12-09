"""Phase 9 (ADR 0014): the Toki Pona chatbot.

One `Agent` runs a conversation from three parts:
- a parser (words -> grammar states);
- a memory (key parts -> answer phrase);
- a speaker (reply slots -> words).

The reference `oracle()` uses the textbook grammar, a dict and `render`. The fly `bot()` uses the
grammar fly, the chained-key memory (binder + recall fly) and the speaker fly. Everything else
is the same code. That code holds the interface rules (glue, counted in ADR 0014): roles from
grammar states, the mi/sina swap, the question-form and act rules, the keys a fact is stored
under, the reply plan, and the cue pointer.

`corpus()` makes conversations from real Tatoeba clauses with the acceptable replies. They come
from the facts the generator chose, not from parsing its own text.
"""

import hashlib
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from chatfly.toki import (
    ACCEPT,
    CLASSES,
    CONTENT,
    END,
    GRAMMAR,
    NAME,
    ROLE,
    VOCAB,
    Binder,
    Fly,
    Odors,
    Recall,
    klass,
    parse,
    tokens,
)

log = logging.getLogger("chatfly")
ROOT = Path(__file__).resolve().parents[2]
SWAP = {"mi": "sina", "sina": "mi"}
SLOTS = ("ctx", "subj", "pred", "obj", "prep", "pobj")
SOCIAL = {  # act -> (user phrases, the reply); conventions, not facts
    "greet": ({"toki", "toki a", "a toki"}, "toki"),
    "thanks": ({"pona", "pona a", "pona tawa sina"}, "pona tawa sina"),
    "farewell": ({"mi tawa", "tawa pona", "mi tawa a"}, "tawa pona"),
}
REPLY = {"command": "mi ken ala", "not_understood": "mi sona ala e toki sina", "unknown": "mi sona ala",
         "new": "pona", "known": "mi sona"}
# the bot's view; "sina seme?" gets the latest predicate told about mi, so the core one is last
PERSONA = ["mi moku ala", "mi lon ilo", "mi pilin pona", "nimi mi li pipi", "mi pipi lili"]


# ---- slots, keys and replies (shared by the oracle and the bot) ----
def slots_of(words, states):
    """Grammar states -> {slot: words} for one clause (a dropped, mi/sina swapped), or None if
    the clause has more than one li, e, prepositional phrase or la (not stored, not asked)."""
    r = [ROLE[s] for s in states]
    if r.count("li") > 1 or r.count("e") > 1 or r.count("prep") > 1 or r.count("la") > 1:
        return None
    if "la" in r:
        i = r.index("la")
        ctx, words, r = tuple(words[:i]), words[i + 1:], r[i + 1:]
    else:
        ctx = ()
    if not words:
        return None
    if words[0] in SWAP and "li" in r:  # "mi mute li ...": the modifiers of a bare mi/sina
        j = r.index("li")  # (read as predicate words until li comes) are the subject
        if all(x == "pred" for x in r[1:j]):
            r = ["subj"] * j + r[j:]
    out = {"ctx": ctx, **{k: tuple(w for w, x in zip(words, r) if x == k and w != "a") for k in SLOTS[1:]}}
    if "o" in r:
        out["o"] = True
    return {k: tuple(SWAP.get(w, w) for w in v) if isinstance(v, tuple) else v for k, v in out.items()}


def render(s):
    """The reference sentence for reply slots."""
    bare = s.get("subj", ()) in (("mi",), ("sina",))
    out = list(s.get("ctx", ())) + (["la"] if s.get("ctx") else []) + list(s.get("subj", ()))
    out += ([] if bare or not s.get("pred") else ["li"]) + list(s.get("pred", ()))
    out += (["e", *s["obj"]] if s.get("obj") else []) + list(s.get("prep", ())) + list(s.get("pobj", ()))
    return out


def cues(s):
    """Reply slots -> the speaker's cue list (slot-tagged words, in render order)."""
    return [(k, w) for k in SLOTS for w in s.get(k, ())]


def keys(f):
    """A told fact {ctx, subj, pred, obj, prep, pobj, neg} -> [(form, key parts, answer)]."""
    S, P, O, neg = f["subj"], f["pred"], f["obj"], f["neg"]
    yn = ("ala",) if neg else ("lon",)
    out = [("yn", (("subj", S), ("pred", P), ("q", ("anu",))), yn),
           ("pred", (("subj", S), ("q", ("li",))), P + (("ala",) if neg else ()))]
    if O:
        out += [("yn", (("subj", S), ("pred", P), ("obj", O), ("q", ("anu",))), yn),
                ("obj", (("subj", S), ("pred", P), ("q", ("e",))), O)]
    if not neg:
        out.append(("subj", (("q", ("seme",)), ("pred", P), ("obj", O or ("-",))), S))
        if len(P) > 1:
            out.append(("pmod", (("subj", S), ("pred", P[:1]), ("q", ("seme",))), P[1:]))
    if f["prep"]:
        out.append(("prep", (("subj", S), ("pred", P), ("prep", f["prep"])), f["pobj"]))
    if f["ctx"]:
        out.append(("ctx", (("subj", S), ("pred", P), ("q", ("la",))), f["ctx"]))
    return out


def as_fact(s):
    """Slots of a statement -> a fact, or None if it cannot be stored."""
    if not s or s.get("o") or not s["subj"] or not s["pred"] or "seme" in sum((s[k] for k in SLOTS), ()):
        return None
    if s["ctx"] and (s["ctx"][0] != "tenpo" or set(s["ctx"]) & {"li", "e", "o", "pi"}):
        return None  # only noun-phrase time contexts are asked about ("tenpo seme la")
    if s["subj"][0] in SWAP and "pi" in s["subj"]:
        return None  # "mi taso pi ...": no subject phrase state to speak it from
    P = s["pred"]
    if "ala" in P[1:] and P.index("ala", 1) == 1 and len(P) > 2 and P[2] == P[0]:
        return None  # "P ala P" is a question form
    neg = P[-1] == "ala" and len(P) > 1
    P = P[:-1] if neg else P
    if "ala" in P or "anu" in sum((s[k] for k in SLOTS), ()) or "en" in sum((s[k] for k in SLOTS), ()):
        return None
    return {**{k: s[k] for k in SLOTS}, "pred": P, "neg": neg}


def p_ala_p(s):
    """The "P ala P" yes/no question: a word-equality check (glue; the act fly sees words, not pairs)."""
    P = s["pred"]
    return len(P) >= 3 and P[1] == "ala" and P[2] == P[0]


def question(s):
    """Slots of a question -> (form, key parts, reply slots with None where the answer goes), or None."""
    if s is None:
        return None
    s = {k: s[k] for k in SLOTS} | ({"o": True} if s.get("o") else {})
    tail = None
    for k in reversed(SLOTS):  # "... anu seme": a yes/no question
        if s[k][-2:] == ("anu", "seme"):
            s[k], tail = s[k][:-2], "yn"
            break
        if s[k]:
            break
    P = s["pred"]
    if tail is None and len(P) >= 3 and P[1] == "ala" and P[2] == P[0]:  # "P ala P"
        s["pred"], tail = (P[0],) + P[3:], "yn"
    S, P, O = s["subj"], s["pred"], s["obj"]
    if tail == "yn":
        if not S or not P or "seme" in S + P + O:
            return None
        parts = (("subj", S), ("pred", P)) + ((("obj", O),) if O else ()) + (("q", ("anu",)),)
        return "yn", parts, s
    if S == ("seme",) and P:
        return "subj", (("q", ("seme",)), ("pred", P), ("obj", O or ("-",))), {**s, "subj": None}
    if not S or "seme" in S:
        return None
    if O == ("seme",):
        return "obj", (("subj", S), ("pred", P), ("q", ("e",))), {**s, "obj": None}
    if P == ("seme",) and not O:
        return "pred", (("subj", S), ("q", ("li",))), {**s, "pred": None}
    if len(P) > 1 and P[-1] == "seme" and "seme" not in P[:-1] and not O:
        return "pmod", (("subj", S), ("pred", P[:-1]), ("q", ("seme",))), {**s, "pred": P[:-1] + (None,)}
    if s["pobj"] == ("seme",) and s["prep"]:
        return "prep", (("subj", S), ("pred", P), ("prep", s["prep"])), {**s, "pobj": None}
    if s["ctx"] == ("tenpo", "seme"):
        return "ctx", (("subj", S), ("pred", P), ("q", ("la",))), {**s, "ctx": None}
    return None


def fill(form, plan, ans):
    """Put the answer phrase in the reply slots."""
    if form == "yn":
        return {**plan, "pred": plan["pred"] + (("ala",) if ans == ("ala",) else ())}
    if form == "pmod":
        return {**plan, "pred": plan["pred"][:-1] + ans}
    slot = {"subj": "subj", "obj": "obj", "pred": "pred", "prep": "pobj", "ctx": "ctx"}[form]
    return {**plan, slot: ans}


def social_slots(text):
    w = text.split()
    st = parse(w)
    return {k: tuple(v) for k, v in zip(SLOTS, ((),) * 6)} | (_raw(w, st) if st else {})


def _raw(words, states):
    """Slots without the swap (for the bot's own fixed replies)."""
    s = slots_of(words, states)
    return {k: tuple(SWAP.get(x, x) for x in v) if isinstance(v, tuple) else v for k, v in s.items()}


def act_table():
    """The act machine over words (the reference, and the act fly's teaching table): a trie of the
    social phrases; o -> command, seme -> question (o wins); END -> the act."""
    phrases = {tuple(p.split()): a for a, (ps, _) in SOCIAL.items() for p in ps}
    trie = {p[:i] for p in phrases for i in range(len(p) + 1)}

    def name(p):
        return "t:" + "_".join(p) if p else "start"

    def clause(w, q=False):
        return "command" if w == "o" else "question" if q or w == "seme" else "clause"
    t = []
    for w in VOCAB + [NAME]:
        t += [(name(p), w, name(p + (w,)) if p + (w,) in trie else clause(w)) for p in sorted(trie)]
        t += [("clause", w, clause(w)), ("question", w, clause(w, True)), ("command", w, "command")]
    t += [(name(p), END, phrases.get(p, "statement")) for p in sorted(trie) if p]
    t += [("clause", END, "statement"), ("question", END, "question"), ("command", END, "command")]
    return t


ACTS = {(a, w): b for a, w, b in act_table()}
# (act, memory outcome) -> the reply: "fill" = the recalled answer in the question's plan
PLAN = {("question", "answer"): "fill", ("question", "none"): "unknown", ("statement", "known"): "known",
        ("statement", "new"): "new"} | {(a, "-"): a for a in [*SOCIAL, "command", "not_understood"]}


def act_rule(words):
    s = "start"
    for w in words + [END]:
        s = ACTS[(s, w)]
    return s


def plan_rule(a, o):
    return PLAN[(a, o)]


class Agent:
    """parse: words -> states or None; mem: .tell(parts, phrase) / .ask(parts) -> phrase or None;
    say: reply slots -> words; act: words -> act; plan: (act, outcome) -> reply."""

    def __init__(self, parse_fn, mem, say_fn, act_fn=act_rule, plan_fn=plan_rule):
        self.parse, self.mem, self.say, self.act_of, self.plan = parse_fn, mem, say_fn, act_fn, plan_fn
        self.fixed = {act: social_slots(r) for act, r in REPLY.items()} | {a: social_slots(r) for a, (_, r) in SOCIAL.items()}

    def tell(self, fact):
        for _, parts, ans in keys(fact):
            self.mem.tell(parts, ans)

    def act(self, text):
        """-> (act, detail) per clause."""
        out = []
        for words in tokens(text):
            if words is None or NAME in words:
                out.append(("not_understood", None))
                continue
            a = self.act_of(words)
            if a in SOCIAL:
                out.append((a, None))
                continue
            st = self.parse(words)
            s = slots_of(words, st) if st else None
            if s is None:
                out.append(("not_understood", None))
            elif a == "command":
                out.append(("command", None))
            elif a == "question" or p_ala_p(s):
                q = question(s)
                out.append(("question", q) if q else ("not_understood", None))
            else:
                f = as_fact(s)
                out.append(("statement", f) if f else ("not_understood", None))
        return out

    def reply(self, text):
        """The reply text; self.last holds what each clause was taken for (the demo shows it)."""
        said, self.last = [], []
        for act, d in self.act(text):
            out, ans = "-", None
            if act == "question":
                ans = self.mem.ask(d[1])
                out = "none" if ans is None else "answer"
            elif act == "statement":
                out = "known" if self.mem.ask(keys(d)[0][1]) == keys(d)[0][2] else "new"
                self.tell(d)
            r = self.plan(act, out)
            self.last.append({"act": act, "form": d[0] if act == "question" else None, "memory": out,
                              "answer": " ".join(ans) if ans else None, "plan": r})
            said.append(self.say(fill(d[0], d[2], ans) if r == "fill" else self.fixed.get(r, self.fixed["not_understood"])))
        return ". ".join(" ".join(w) for w in said)


class DictMemory:
    def __init__(self):
        self.d = {}

    def tell(self, parts, ans):
        self.d[parts] = ans

    def ask(self, parts):
        return self.d.get(parts)


def oracle():
    a = Agent(parse, DictMemory(), render)
    for p in PERSONA:
        a.tell(_persona(p))
    return a


def _persona(p):
    """A persona sentence is in the bot's own view: no swap."""
    return as_fact(_raw(p.split(), parse(p.split())))


# ---- the corpus ----
def tatoeba_facts():
    """Facts from real clauses (reference parse, user's view = the bot's view swapped)."""
    path = ROOT / "data/tatoeba/tok_sentences.tsv"
    out, seen = [], set()
    for line in path.read_text(encoding="utf8").splitlines():
        for w in tokens(line.split("\t")[2]):
            if not w or NAME in w or len(w) > 12 or " ".join(w) in set().union(*(ph for ph, _ in SOCIAL.values())):
                continue
            st = parse(w)
            f = as_fact(slots_of(w, st)) if st else None
            if f and " ".join(w) not in seen and _user_text(f) == w and all(_round_trip(x, f) for x in forms_of(f)):
                seen.add(" ".join(w))
                out.append(f)
    return out


def _round_trip(form, f):
    """The question text of a form parses back to that form (e.g. "tawa ala tawa" does not: the
    grammar reads the second tawa as a preposition)."""
    t = _q_text(form, f)
    st = parse(t)
    q = question(slots_of(t, st)) if st else None
    return q is not None and q[0] == form.removesuffix("_ala")


def _user_text(f):
    """What the user says to tell fact f (their view)."""
    sw = {k: tuple(SWAP.get(x, x) for x in v) for k, v in f.items() if k in SLOTS}
    return render({**sw, "pred": sw["pred"] + (("ala",) if f["neg"] else ())})


def _q_text(form, f):
    """What the user says to ask form about fact f."""
    sw = {k: tuple(SWAP.get(x, x) for x in v) for k, v in f.items() if k in SLOTS}
    S, P, O = sw["subj"], sw["pred"], sw["obj"]
    if form == "yn":
        return render({"subj": S, "pred": P, "obj": O}) + ["anu", "seme"]
    if form == "yn_ala":
        return render({"subj": S, "pred": (P[0], "ala") + P, "obj": O})
    if form == "obj":
        return render({"subj": S, "pred": P, "obj": ("seme",)})
    if form == "pred":
        return render({"subj": S, "pred": ("seme",)})
    if form == "pmod":
        return render({"subj": S, "pred": P[:1] + ("seme",)})
    if form == "subj":
        return render({"subj": ("seme",), "pred": P, "obj": O})
    if form == "prep":
        return render({"subj": S, "pred": P, "obj": O, "prep": sw["prep"], "pobj": ("seme",)})
    return render({"ctx": ("tenpo", "seme"), "subj": S, "pred": P, "obj": O})


def forms_of(f):
    out = ["yn", "yn_ala", "pred"] + (["obj"] if f["obj"] else []) + (["subj"] if not f["neg"] else [])
    out += (["pmod"] if len(f["pred"]) > 1 and not f["neg"] and not f["obj"] else []) + (["prep"] if f["prep"] else [])
    out += ["ctx"] if f["ctx"] else []
    # yn_ala repeats the first predicate word: only when that word is not a preposition-like head
    return [x for x in out if x != "yn_ala" or (len(f["pred"]) >= 1 and f["pred"][0] not in ("ala",))]


def corpus(cfg, seed, facts):
    """One conversation: [(user text, set of acceptable replies)]. The world model: the same
    keys rule (latest wins) over the facts the generator chose; subject questions accept every
    subject told with that (P, O)."""
    c = cfg["corpus"]
    rng = np.random.default_rng([seed, 9, 30])
    pool = [facts[i] for i in rng.permutation(len(facts))[:c["n_pool"]]]
    told_pool, unknown_pool = pool[:c["n_pool"] // 2], pool[c["n_pool"] // 2:]
    world, subjects, told = {}, {}, []
    def tell(f):
        for _, parts, ans in keys(f):
            world[parts] = ans
            if parts[0] == ("q", ("seme",)):
                subjects.setdefault(parts, set()).add(ans)
    for p in PERSONA:
        f = _persona(p)
        tell(f)
        told.append(f)
    turns = []
    acts = list(c["p_turn"])
    for _ in range(c["n_turns"]):
        a = acts[int(rng.choice(len(acts), p=list(c["p_turn"].values())))]
        if a == "tell" or (a in ("retell", "change", "ask") and len(told) <= len(PERSONA)):
            f = told_pool[len(told) % len(told_pool)]
            same = world.get(keys(f)[0][1]) == keys(f)[0][2]
            turns.append((" ".join(_user_text(f)), {REPLY["known" if same else "new"]}))
            tell(f)
            told.append(f)
        elif a == "retell":
            f = told[int(rng.integers(len(told)))]
            if f in [_persona(p) for p in PERSONA]:
                continue
            same = world.get(keys(f)[0][1]) == keys(f)[0][2]
            turns.append((" ".join(_user_text(f)), {REPLY["known" if same else "new"]}))
            tell(f)
        elif a == "change":  # a change of mind: the other polarity
            f = told[int(rng.integers(len(PERSONA), len(told)))]
            g = {**f, "neg": not f["neg"]}
            same = world.get(keys(g)[0][1]) == keys(g)[0][2]
            turns.append((" ".join(_user_text(g)), {REPLY["known" if same else "new"]}))
            tell(g)
            told.append(g)
        elif a in ("ask", "ask_unknown"):
            f = told[int(rng.integers(len(told)))] if a == "ask" else unknown_pool[int(rng.integers(len(unknown_pool)))]
            fs = forms_of(f)
            form = fs[int(rng.integers(len(fs)))]
            text = _q_text(form, f)
            if not _round_trip(form, f):  # a changed-mind or persona fact may not have every form
                continue
            kind, parts, plan = question(slots_of(text, parse(text)))
            if parts[0] == ("q", ("seme",)):
                ok = {" ".join(render(fill(kind, plan, s))) for s in subjects.get(parts, ())}
            else:
                ok = {" ".join(render(fill(kind, plan, world[parts])))} if parts in world else set()
            turns.append((" ".join(text), ok or {REPLY["unknown"]}))
        elif a == "social":
            act = ["greet", "thanks", "farewell", "command"][int(rng.integers(4))]
            if act == "command":
                f = told_pool[int(rng.integers(len(told_pool)))]
                sw = {k: tuple(SWAP.get(x, x) for x in f[k]) for k in SLOTS}
                text = " ".join(["o", *sw["pred"]] + (["e", *sw["obj"]] if sw["obj"] else []) + list(sw["prep"] + sw["pobj"]))
                turns.append((text, {REPLY["command"]}))
            else:
                ph = sorted(SOCIAL[act][0])
                turns.append((ph[int(rng.integers(len(ph)))], {SOCIAL[act][1]}))
        else:  # not understood: a word salad, or a clause with a word outside nimi pu
            f = told_pool[int(rng.integers(len(told_pool)))]
            w = list(_user_text(f))
            text = " ".join(rng.permutation(w)) if rng.random() < 0.5 else " ".join(w[:1] + ["kijetesantakalu"] + w[1:])
            if parse(text.split()) is not None and "kijetesantakalu" not in text:
                continue
            turns.append((text, {REPLY["not_understood"]}))
    return turns


def exp_corpus9(cfg: dict, seed: int) -> dict:
    """9a: the oracle on every conversation must score 1.0."""
    cfg = {**yaml.safe_load((ROOT / cfg["base"]).read_text()), **cfg}
    facts = tatoeba_facts()
    rows = []
    for s in cfg["seeds"]:
        turns = corpus(cfg, s, facts)
        a = oracle()
        wrong, ok = [], 0
        for t, good in turns:
            r = a.reply(t)
            ok += r in good
            if r not in good and len(wrong) < 5:
                wrong.append((t, r, sorted(good)))
        rows.append({"seed": s, "turns": len(turns), "oracle": ok / len(turns), "wrong": wrong})
        log.info("%s", rows[-1])
    return {"n_facts": len(facts), "rows": rows, "oracle_min": min(r["oracle"] for r in rows)}


# ---- the fly parts ----
def table_fly(cfg, seed, salt, table, g, control=None, tags=("a", "b")):
    """A fly taught a table [(a, b, out)]: it smells od(a) | od(b) and says out (probe P3's
    schedule: epochs of shuffled teaching, then rehearsal of what it gets wrong). Returns a
    memoized read (a, b) -> out or None; the rate model is deterministic and the fly is not
    taught any more."""
    od = Odors(cfg, seed + 100 * salt, cfg["mb"]["n_pn"], cfg["tokens"]["pn_active_frac"])
    fly = Fly(cfg, seed, salt, sorted({o for *_, o in table}), {**g["fly"], "n_pn": od.n_pn}, control)

    def x(a, b):
        return np.maximum(od(tags[0], a), od(tags[1], b))
    rng = np.random.default_rng([seed, 9, salt])
    for _ in range(g["epochs"]):
        for i in rng.permutation(len(table)):
            fly.teach(x(*table[i][:2]), table[i][2])
    for _ in range(g["rehearse"]):
        for i in rng.permutation(len(table)):
            if fly.read(x(*table[i][:2]))[0] != table[i][2]:
                fly.teach(x(*table[i][:2]), table[i][2])
    memo = {}

    def read(a, b):
        if (a, b) not in memo:
            memo[(a, b)] = fly.read(x(a, b))[0]
        return memo[(a, b)]
    return read


def grammar_fly(cfg, seed, g, control=None):
    """The grammar fly (probe P3): smells (state, class), says the next state or X. Returns a
    parser: words -> states (None = rejected)."""
    table = [(s, c, GRAMMAR[s].get(c, "X")) for s in GRAMMAR for c in CLASSES]
    table += [(s, "EOS", "S0" if s in ACCEPT else "X") for s in GRAMMAR]
    read = table_fly(cfg, seed, 5, table, g, control, ("s", "c"))

    def step(s, c):
        return read(s, c) or "X"

    def run(words):
        s, out = "S0", []
        for w in words + ["EOS"]:
            s = step(s, klass(w) if w != "EOS" else "EOS")
            if s == "X":
                return None
            out.append(s)
        return out[:-1]
    run.step = step  # the speaker tracks its reply's state with the same fly
    return run


def act_fly(cfg, seed, g, control=None):
    """The act fly: smells (act state, word), says the next act state; at END, the act."""
    read = table_fly(cfg, seed, 6, act_table(), g, control, ("s", "w"))

    def act(words):
        s = "start"
        for w in words + [END]:
            s = read(s, w)
            if s is None:
                return "not_understood"
        return s
    act.read = read
    return act


def plan_fly(cfg, seed, g, control=None):
    """The reply-plan fly: smells (act, memory outcome), says which reply."""
    read = table_fly(cfg, seed, 8, [(a, o, r) for (a, o), r in PLAN.items()], g, control, ("act", "out"))
    return lambda a, o: read(a, o) or "not_understood"


def speaker_patterns(replies):
    """Reply slot dicts -> {(state, prev slot, cue slot, cue class): "copy" | particle | END}, read
    off the reference renderings; ValueError if two replies need different words in one context."""
    pat = {}
    for s in replies:
        cs, target, state, prev, k = cues(s), render(s) + [END], "S0", "-", 0
        for w in target:
            cue = cs[k] if k < len(cs) else ("-", "-")
            key = (state, prev, cue[0], klass(cue[1]) if cue[0] != "-" else "-")
            out = "copy" if k < len(cs) and w == cue[1] else w
            if pat.setdefault(key, out) != out:
                raise ValueError(f"speaker context {key}: {pat[key]} vs {out} in {s}")
            if w == END:
                break
            if out == "copy":
                prev, k = cue[0], k + 1
            state = GRAMMAR[state][klass(w)]
    return pat


def speaker_table(pat, words):
    """Patterns over word classes -> every (state, prev, (slot, word)) -> word the speaker is taught."""
    t = []
    for (state, prev, role, c), out in pat.items():
        if role == "-":
            t.append((state, prev, ("-", "-"), out))
            continue
        for w in words:
            if klass(w) == c:
                t.append((state, prev, (role, w), w if out == "copy" else out))
    return t


def speaker_fly(cfg, seed, sp, replies, step, control=None):
    """The speaker (probe P4 with the previous cue's slot in its state odor). step: the grammar
    fly's (state, class) -> state, which tracks the reply. Returns say: reply slots -> words."""
    words = CONTENT + ["pi"]
    tab = speaker_table(speaker_patterns(replies), words)
    od = Odors(cfg, seed + 700, cfg["mb"]["n_pn"], cfg["tokens"]["pn_active_frac"])
    fly = Fly(cfg, seed, 4, words + ["li", "e", "la", END], {**sp["fly"], "n_pn": od.n_pn, "code": tuple(sp["code"])}, control)

    def x(state, prev, cue):
        return np.maximum(od("s", state, prev), od(*cue))
    rng = np.random.default_rng([seed, 9, 5])
    reps = [sp["end_reps"] if o == END else 1 for *_, o in tab]
    order = np.repeat(np.arange(len(tab)), reps)
    for _ in range(sp["epochs"]):
        for i in rng.permutation(order):
            fly.teach(x(*tab[i][:3]), tab[i][3])
    for _ in range(sp["rehearse"]):
        for i in rng.permutation(len(tab)):
            if fly.read(x(*tab[i][:3]))[0] != tab[i][3]:
                fly.teach(x(*tab[i][:3]), tab[i][3])

    def say(s):
        cs, state, prev, k, out = cues(s), "S0", "-", 0, []
        while len(out) < 24:
            cue = cs[k] if k < len(cs) else ("-", "-")
            w = fly.read(x(state, prev, cue))[0]
            if w is None or w == END:
                break
            out.append(w)
            if k < len(cs) and w == cue[1]:  # the cue pointer (glue; a fly in 8h)
                prev, k = cue[0], k + 1
            state = step(state, klass(w))
            if state == "X":
                break
        return out
    say.n_contexts = len(tab)
    say.table = float(np.mean([fly.read(x(*t[:3]))[0] == t[3] for t in tab]))
    return say


def reply_slots(facts):
    """Every reply the bot can give about these facts, plus its fixed replies (speaker teaching)."""
    out = [social_slots(r) for r in REPLY.values()] + [social_slots(r) for _, r in SOCIAL.values()]
    for f in facts:
        sw = {k: f[k] for k in SLOTS}
        out.append({**sw, "pred": f["pred"] + (("ala",) if f["neg"] else ())})
        for form in forms_of(f):
            if not _round_trip(form, f):  # a persona fact may not have every form (as in corpus())
                continue
            t = _q_text(form, f)
            kind, _, plan = question(slots_of(t, parse(t)))
            ans = {"yn": ("ala",) if f["neg"] else ("lon",), "obj": f["obj"], "pred": f["pred"] + (("ala",) if f["neg"] else ()),
                   "subj": f["subj"], "pmod": f["pred"][1:], "prep": f["pobj"], "ctx": f["ctx"]}[kind]
            out.append(fill(kind, plan, ans))
    return out


FACTS = []


class IdealBinder:
    """The ceiling (9d): a fresh random odor for every pair of odors, i.e. a binder with no overlap
    between keys. Not a fly; it shows what the binder costs."""

    def __init__(self, od):
        self.od = od

    def __call__(self, x, y):
        return self.od("hash", hashlib.sha1(x.tobytes() + y.tobytes()).hexdigest())

    phrase = Binder.phrase


class FlyMemory:
    """Chained keys (binder) into one recall fly (probe P2): .tell(parts, phrase), .ask(parts)."""

    def __init__(self, cfg, seed, m, control=None):
        od = Odors(cfg, seed, m["n_pn"], m["pn_active_frac"])
        self.b = IdealBinder(od) if control == "ideal_hash" else Binder(cfg, seed, od, m["binder"], "no_kc" if control == "binder_no_kc" else None)
        f = {**m["memory"], "n_pn": od.n_pn, "code": tuple(m["code"])}
        self.r = Recall(cfg, seed, self.b, f, CONTENT + ["pi"], "no_kc" if control == "memory_no_kc" else None)
        self.n_teach, self.thr, self.keys = m["n_teach"], m["threshold"], {}

    def key(self, parts):
        if parts not in self.keys:
            h = self.b.phrase(*parts[0])
            for role, ws in parts[1:]:
                h = self.b(h, self.b.phrase(role, ws))
            self.keys[parts] = h
        return self.keys[parts]

    # a misparse (9d gate, grammar_no_kc, seed 47) can put a particle in an answer ("e": the recall
    # fly has no label for it) or leave a key part empty (no odor to smell): not stored / unknown
    def tell(self, parts, ans):
        if any(not ws for _, ws in parts) or any(w not in self.r.fly.idx for w in ans):
            return
        self.r.tell(self.key(parts), ans, self.n_teach)

    def ask(self, parts):
        if any(not ws for _, ws in parts):
            return None
        return self.r.ask(self.key(parts), self.thr)


def fly_agent(cfg, seed, control=None, parse_fn=None):
    """The bot. With cfg["speaker"] the speaker fly says the replies (9d), tracking its reply's
    state with the grammar fly; without it, the reference render does (9b)."""
    def ctl(part):
        return "no_kc" if control == f"{part}_no_kc" else None
    parse_fn = parse_fn or grammar_fly(cfg, seed, cfg["grammar"], ctl("grammar"))
    if "speaker" in cfg:
        if not FACTS:
            FACTS.extend(tatoeba_facts())
        # the speaker's patterns are over (state, slot, word class), read off every reply form of
        # the usable facts; it is taught every content word in each pattern
        # the persona's facts are in the teaching too (9d selection: "mi lon ilo" was never taught)
        facts = FACTS + [_persona(p) for p in PERSONA]
        say = speaker_fly(cfg, seed, cfg["speaker"], reply_slots(facts), parse_fn.step, ctl("speaker"))
    else:
        say = render
    a = Agent(parse_fn, FlyMemory(cfg, seed, cfg["memory9"], control), say,
              act_fly(cfg, seed, cfg["act"], ctl("act")) if "act" in cfg else act_rule,
              plan_fly(cfg, seed, cfg["plan"], ctl("plan")) if "plan" in cfg else plan_rule)
    for p in PERSONA:
        a.tell(_persona(p))
    return a


def merge(a, b):
    """a with b's values, nested dicts merged."""
    return {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}


def _form_of(text):
    w = text.split()
    st = parse(w)
    q = question(slots_of(w, st)) if st else None
    return q[0] if q else None


def _cjob(args):
    """One conversation with the fly agent; replies scored per question form (render speaks)."""
    setting, cfg, seed = args
    if not FACTS:
        FACTS.extend(tatoeba_facts())
    c = merge(cfg, cfg.get("settings", {}).get(setting, {}))
    ctl = c.get("control")
    t0 = time.time()
    turns = corpus(c, seed, FACTS)
    a = fly_agent(c, seed, ctl)
    by, wrong, gram = {}, [], []  # gram: each reply clause parses by the reference grammar (9e)
    speaker_table_acc = getattr(a.say, "table", None)
    for text, good in turns:
        r = a.reply(text)
        form = _form_of(text) if "seme" in text or " ala " in f" {text} " else None
        kind = (form + ("_unknown" if good == {REPLY["unknown"]} else "")) if form else "other"
        by.setdefault(kind, []).append(r in good)
        gram.append(all(parse(c.split()) is not None for c in r.split(". ")))
        if r not in good and len(wrong) < 8:
            wrong.append((text, r, sorted(good)[:2]))
    out = {"setting": setting, "seed": seed, "all": float(np.mean([x for v in by.values() for x in v])),
           **{k: [float(np.mean(v)), len(v)] for k, v in sorted(by.items())}, "wrong": wrong, "s": round(time.time() - t0, 1)}
    out["grammatical"] = float(np.mean(gram))
    if speaker_table_acc is not None:
        out["speaker_table"] = speaker_table_acc
    known = [x for k, v in by.items() if k not in ("other",) and not k.endswith("_unknown") for x in v]
    unknown = [x for k, v in by.items() if k.endswith("_unknown") for x in v]
    out["known_q"], out["unknown_q"] = float(np.mean(known)), float(np.mean(unknown)) if unknown else 1.0
    log.info("%s", {k: v for k, v in out.items() if k != "wrong"})
    return out


def exp_chat9(cfg: dict, seed: int) -> dict:
    cfg = {**yaml.safe_load((ROOT / cfg["base"]).read_text()), **cfg}
    for part, src in cfg.get("parts", {}).items():
        cfg[part] = yaml.safe_load((ROOT / src).read_text())[part]
    jobs = [(st, cfg, s) for st in cfg["run"] for s in cfg["seeds"]]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        rows = list(ex.map(_cjob, jobs))
    summary = {}
    for st in cfg["run"]:
        rs = [r for r in rows if r["setting"] == st]
        keys_ = sorted({k for r in rs for k in r if isinstance(r[k], list) and k != "wrong"})
        summary[st] = {"all": [round(float(np.mean([r["all"] for r in rs])), 3), round(float(np.min([r["all"] for r in rs])), 3)],
                       "known_q": [round(float(np.mean([r["known_q"] for r in rs])), 3), round(float(np.min([r["known_q"] for r in rs])), 3)],
                       "unknown_q": [round(float(np.mean([r["unknown_q"] for r in rs])), 3), round(float(np.min([r["unknown_q"] for r in rs])), 3)],
                       **{k: [round(float(np.mean([r[k][0] for r in rs if k in r])), 3), round(float(np.min([r[k][0] for r in rs if k in r])), 3),
                              int(sum(r[k][1] for r in rs if k in r))] for k in keys_}}
        for k in ("speaker_table", "grammatical"):
            if any(k in r for r in rs):
                v = [r[k] for r in rs if k in r]
                summary[st][k] = [round(float(np.mean(v)), 4), round(float(np.min(v)), 4)]
        log.info("%s %s", st, summary[st])
    return {"rows": rows, "summary": summary}


def _ajob(args):
    """9c: the act fly and the reply-plan fly against their tables, and the act fly on the
    corpus's utterances against the act rule."""
    cfg, seed, control = args
    if not FACTS:
        FACTS.extend(tatoeba_facts())
    t0 = time.time()
    ctl = "no_kc" if control else None
    table = act_table()
    act = act_fly(cfg, seed, cfg["act"], ctl)
    plan = plan_fly(cfg, seed, cfg["plan"], ctl)
    utts = [w for text, _ in corpus(cfg, seed, FACTS) for w in tokens(text) if w is not None and NAME not in w]
    out = {"control": control or "fly", "seed": seed, "act_rows": len(table),
           "act_table": float(np.mean([act.read(a, w) == b for a, w, b in table])),
           "act_utterances": float(np.mean([act(w) == act_rule(w) for w in utts])), "n_utterances": len(utts),
           "plan_table": float(np.mean([plan(a, o) == r for (a, o), r in PLAN.items()])), "s": round(time.time() - t0, 1)}
    log.info("%s", out)
    return out


def exp_acts9(cfg: dict, seed: int) -> dict:
    cfg = {**yaml.safe_load((ROOT / cfg["base"]).read_text()), **cfg}
    for part, src in cfg.get("parts", {}).items():
        cfg[part] = yaml.safe_load((ROOT / src).read_text())[part]
    jobs = [(cfg, s, c) for c in [None, "no_kc"] for s in cfg["seeds"]]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        rows = list(ex.map(_ajob, jobs))
    summary = {}
    for c in ("fly", "no_kc"):
        rs = [r for r in rows if r["control"] == c]
        summary[c] = {k: [round(float(np.mean([r[k] for r in rs])), 3), round(float(np.min([r[k] for r in rs])), 3)]
                      for k in ("act_table", "act_utterances", "plan_table")}
        log.info("%s %s", c, summary[c])
    return {"rows": rows, "summary": summary}


# ---- the demo (9e) ----
def load_cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg = {**yaml.safe_load((ROOT / cfg["base"]).read_text()), **cfg}
    for part, src in cfg.get("parts", {}).items():
        cfg[part] = yaml.safe_load((ROOT / src).read_text())[part]
    return cfg


def main(argv=None):
    """Talk to the fly bot in the terminal. An empty line quits."""
    import argparse
    p = argparse.ArgumentParser(description="Talk to the Toki Pona fly bot (rate model).")
    p.add_argument("config", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    print("Teaching the flies (a few minutes)...")
    bot = fly_agent(load_cfg(a.config), a.seed)
    print("Speak Toki Pona: tell it things, ask about them (seme, anu seme, X ala X). Empty line quits.")
    while line := input("> ").strip():
        print(bot.reply(line) or "...")


if __name__ == "__main__":
    main()
