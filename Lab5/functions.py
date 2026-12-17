import numpy as np


def himmelblau(x):
    a, b = x
    return float((a * a + b - 11) ** 2 + (a + b * b - 7) ** 2)


functions = {
    "himmelblau": dict(
        name="Химмельблау",
        f=himmelblau,
        bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        f_min=0.0,
        x_min=[(3.0, 2.0), (-2.805118, 3.131312), (-3.779310, -3.283186), (3.584428, -1.848126)],
        constraints=None,
    ),
}
