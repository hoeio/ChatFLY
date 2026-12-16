"""Age (turns since last stored) of the key each known question asks, per form, via the oracle."""
import sys

import numpy as np
import yaml

from chatfly import toki_bot as tb

cfg = yaml.safe_load(open("configs/phase10_split1200.yaml"))
cfg = {**yaml.safe_load(open(cfg["base"])), **cfg}
for p, src in cfg["parts"].items():
    cfg[p] = yaml.safe_load(open(src))[p]
c = tb.merge(cfg, cfg["settings"]["r8_m128"])
tb.FACTS.extend(tb.tatoeba_facts())
ages = {}
for seed in [int(x) for x in sys.argv[1:]]:
    turns = tb.corpus(c, seed, tb.FACTS)
    a = tb.oracle()
    t_of, now = {}, [0]
    tell = a.mem.tell
    a.mem.tell = lambda parts, ans: (t_of.__setitem__(parts, now[0]), tell(parts, ans))
    ask = a.mem.ask

    def asked(parts):
        r = ask(parts)
        if r is not None and parts in t_of:
            asked.last = now[0] - t_of[parts]
        return r
    a.mem.ask = asked
    for i, (text, good) in enumerate(turns):
        now[0], asked.last = i, None
        form = tb._form_of(text) if "seme" in text or " ala " in f" {text} " else None
        a.reply(text)
        if form and asked.last is not None and "mi sona ala" not in good:
            ages.setdefault(form, []).append(asked.last)
for f, v in sorted(ages.items()):
    v = np.array(v)
    print(f"{f:5s} n={len(v):4d} median={np.median(v):6.0f} p90={np.percentile(v, 90):6.0f} frac>2000={np.mean(v > 2000):.2f}")
