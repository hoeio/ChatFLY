from pathlib import Path

import numpy as np
import yaml

from chatfly.toki import Binder, Odors, parse, roles, slots


def test_grammar_roles():
    assert roles(["jan", "pona", "mi", "li", "moku", "e", "kili", "lon", "tomo"]) == [
        "subj", "subj", "subj", "li", "pred", "e", "obj", "prep", "pobj"]
    assert parse(["tenpo", "ni", "la", "mi", "wile", "pali", "e", "ijo", "pi", "pona", "mute"])
    assert parse(["li", "e", "jan"]) is None
    assert slots(["sina", "pona", "ala"]) == (("sina",), ("pona",), (), True)


def test_binder_is_deterministic_and_order_sensitive():
    cfg = yaml.safe_load(Path("configs/phase9_base.yaml").read_text())
    od = Odors(cfg, 1, 300, 0.1)
    b = Binder(cfg, 1, od, {"n_kc": 4000, "kc_theta": 650, "fan_out": 30, "signed": True, "weighted": False})
    k = b.phrase("subj", ("jan", "pona"))
    assert np.array_equal(k, b.phrase("subj", ("jan", "pona")))
    assert (k > 100).sum() == 30 and not np.array_equal(k, b.phrase("subj", ("jan", "ike")))
    swapped = b.phrase("subj", ("pona", "jan"))  # the 9b gate's failure: "jo esun" = "esun jo"
    assert ((k > 100) & (swapped > 100)).sum() < 15


def test_recall_routes_keys_over_flies():
    from chatfly.toki import Recall
    cfg = yaml.safe_load(Path("configs/phase9_base.yaml").read_text())
    od = Odors(cfg, 1, 300, 0.1)
    b = Binder(cfg, 1, od, {"n_kc": 2000, "kc_theta": 650, "fan_out": 30, "signed": True, "weighted": False})
    r = Recall(cfg, 1, b, {"n_kc": 2000, "kc_theta": 650, "n_pn": 300, "code": (2, 20), "n_flies": 4}, ["jan", "pona"])
    keys = [od("k", i) for i in range(200)]
    used = [r.flies.index(r.route(k)) for k in keys]
    assert used == [r.flies.index(r.route(k)) for k in keys]  # deterministic
    assert min(np.bincount(used, minlength=4)) > 25  # every fly gets a share
    r.tell(keys[0], ("jan", "pona"), 5)
    assert r.ask(keys[0], 0.5) == ("jan", "pona") and r.ask(keys[1], 0.5) is None


def test_recall_forgets_old_phrases():
    from chatfly.toki import Recall
    cfg = yaml.safe_load(Path("configs/phase9_base.yaml").read_text())
    od = Odors(cfg, 1, 300, 0.1)
    b = Binder(cfg, 1, od, {"n_kc": 2000, "kc_theta": 650, "fan_out": 30, "signed": True, "weighted": False})
    r = Recall(cfg, 1, b, {"n_kc": 40000, "kc_theta": 650, "n_pn": 300, "code": (2, 20), "forget": 0.2}, ["jan", "pona"])
    r.tell(od("k", 0), ("jan",), 5)
    assert r.ask(od("k", 0), 0.5) == ("jan",)
    for i in range(1, 8):
        r.tell(od("k", i), ("pona",), 5)
    assert r.ask(od("k", 0), 0.5) is None  # faded back toward w0: declined, not misread
