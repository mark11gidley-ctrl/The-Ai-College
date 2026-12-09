from aistudio.sweep import tpe_search, random_search


def test_tpe_finds_a_better_point_than_random_on_a_known_objective():
    space = {"x": list(range(0, 101, 5)), "y": list(range(0, 101, 5))}

    def loss(o):  # minimum at x=60, y=35
        return (o["x"] - 60) ** 2 + (o["y"] - 35) ** 2

    tpe = tpe_search(space, loss, n=40, seed=1)
    best_tpe = min(t["loss"] for t in tpe)
    rnd = random_search(space, 40, seed=1)
    best_rnd = min(loss(o) for o in rnd)
    assert best_tpe <= best_rnd
    assert best_tpe <= 100  # close to the optimum


def test_tpe_is_seeded_and_records_every_trial():
    space = {"a": [1, 2, 3], "b": ["x", "y"]}
    f = lambda o: o["a"] + (0 if o["b"] == "x" else 1)  # noqa: E731
    r1 = tpe_search(space, f, n=10, seed=3)
    r2 = tpe_search(space, f, n=10, seed=3)
    assert r1 == r2 and len(r1) == 10
