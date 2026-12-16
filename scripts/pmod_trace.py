"""Phase 10 diagnosis (ADR 0015): trace every pmod question at ~1200 facts (rule routing, 8 x 128000): the word and confidence the memory read per step. Usage: pmod_trace.py SEED..."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from chatfly import toki_bot as tb
from chatfly.toki import END

ROOT = Path(__file__).resolve().parents[1]


def job(seed):
    cfg = yaml.safe_load((ROOT / "configs/phase10_split1200.yaml").read_text())
    cfg = {**yaml.safe_load((ROOT / cfg["base"]).read_text()), **cfg}
    for part, src in cfg["parts"].items():
        cfg[part] = yaml.safe_load((ROOT / src).read_text())[part]
    c = tb.merge(cfg, cfg["settings"]["r8_m128"])
    if not tb.FACTS:
        tb.FACTS.extend(tb.tatoeba_facts())
    turns = tb.corpus(c, seed, tb.FACTS)
    a = tb.fly_agent(c, seed)
    R = a.mem.r
    trace = []
    orig = R.ask

    def ask(key, thr, max_len=24):
        steps, k = [], key
        while len(steps) < max_len:
            fl = R.route(k)
            w, cf = fl.read(k)
            steps.append((w, round(cf, 3)))
            if w is None or cf < thr or w == END:
                break
            k = R.b(k, R.od("ans", w))
        trace.append(steps)
        return orig(key, thr, max_len)
    R.ask = ask
    out = []
    for i, (text, good) in enumerate(turns):
        trace.clear()
        r = a.reply(text)
        if tb._form_of(text) == "pmod":
            out.append({"i": i, "text": text, "reply": r, "good": sorted(good)[:3], "ok": r in good,
                        "steps": [s for s in trace]})
    return seed, out


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]] or [20, 21, 22]
    with ProcessPoolExecutor(len(seeds)) as ex:
        res = dict(ex.map(job, seeds))
    Path(sys.argv[0]).with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for s, rows in res.items():
        print(s, sum(r["ok"] for r in rows), "/", len(rows))
