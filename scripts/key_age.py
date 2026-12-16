"""Phase 10 diagnosis (ADR 0015): age (turns since last stored) of the key each known question asks,
per question form, by replaying the ~1200-fact corpus through the oracle. Usage: key_age.py SEED..."""
import sys
from pathlib import Path

import numpy as np
import yaml

from chatfly import toki_bot as tb

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return yaml.safe_load((ROOT / path).read_text())


def ages_of(c, seed, ages):
    turns = tb.corpus(c, seed, tb.FACTS)
    a = tb.oracle()
    t_of, now, last = {}, [0], [None]
    tell, ask = a.mem.tell, a.mem.ask

    def told(parts, ans):
        t_of[parts] = now[0]
        tell(parts, ans)

    def asked(parts):
        r = ask(parts)
        if r is not None and parts in t_of:
            last[0] = now[0] - t_of[parts]
        return r
    a.mem.tell, a.mem.ask = told, asked
    for i, (text, good) in enumerate(turns):
        now[0], last[0] = i, None
        form = tb._form_of(text) if "seme" in text or " ala " in f" {text} " else None
        a.reply(text)
        if form and last[0] is not None and "mi sona ala" not in good:
            ages.setdefault(form, []).append(last[0])


if __name__ == "__main__":
    cfg = load("configs/phase10_split1200.yaml")
    cfg = {**load(cfg["base"]), **cfg}
    for p, src in cfg["parts"].items():
        cfg[p] = load(src)[p]
    c = tb.merge(cfg, cfg["settings"]["r8_m128"])
    tb.FACTS.extend(tb.tatoeba_facts())
    ages = {}
    for seed in [int(x) for x in sys.argv[1:]]:
        ages_of(c, seed, ages)
    for f, v in sorted(ages.items()):
        v = np.array(v)
        print(f"{f:5s} n={len(v):4d} median={np.median(v):6.0f} p90={np.percentile(v, 90):6.0f} frac>2000={np.mean(v > 2000):.2f}")
