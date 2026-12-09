# rate binder: how much does a perturbed input key change the next key? (hash sensitivity)
from pathlib import Path

import numpy as np
import yaml

from chatfly.toki import Binder, Odors

cfg = yaml.safe_load(Path("configs/phase9_base.yaml").read_text())
od = Odors(cfg, 20, 300, 0.10)
b = Binder(cfg, 20, od, {"n_kc": 16000, "kc_theta": 650, "fan_out": 30, "signed": True, "weighted": False})
rng = np.random.default_rng(0)
for flip in (1, 2, 3, 5, 10):
    ov = []
    for i in range(30):
        x = od("subj", f"w{i}"); y = od("ans", f"v{i}")
        on, off = np.flatnonzero(x > od.off), np.flatnonzero(x == od.off)
        x2 = x.copy(); x2[rng.choice(on, flip, replace=False)] = od.off; x2[rng.choice(off, flip, replace=False)] = od.on
        a, c = b(x, y) > od.off, b(x2, y) > od.off
        ov.append((a & c).sum() / od.k)
    print(f"input overlap {1-flip/od.k:.2f} -> next key overlap {np.mean(ov):.2f}")
