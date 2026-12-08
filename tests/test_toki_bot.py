from chatfly.toki_bot import act_rule, merge


def test_act_rule():
    cases = {"toki": "greet", "toki a": "greet", "pona tawa sina": "thanks", "mi tawa": "farewell",
             "pona tawa mi": "statement", "mi moku": "statement", "toki seme": "question",
             "sina moku e seme": "question", "o moku": "command", "seme li o moku": "command"}
    for text, act in cases.items():
        assert act_rule(text.split()) == act, text


def test_merge():
    assert merge({"a": {"x": 1, "y": 2}, "b": 3}, {"a": {"y": 5}}) == {"a": {"x": 1, "y": 5}, "b": 3}
