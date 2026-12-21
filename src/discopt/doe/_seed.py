"""One meaning for ``seed=`` across the package.

The generators hand ``seed`` to ``random.Random``, ``numpy.random.default_rng``
and ``scipy.stats.qmc``, and some offset it (``seed + k``) for an independent
stream. ``random.Random`` refuses numpy integers and generators, so before this
helper ``seed=np.int64(3)`` (what ``rng.integers`` returns) and
``seed=np.random.default_rng(0)`` failed deep inside, with a ``TypeError`` that
named neither the argument nor the function. Each public generator now
normalizes its seed once, on entry, so everything downstream sees a plain
``int`` or ``None``.

numpy only, so it works in the browser build.
"""

from __future__ import annotations

import numbers

import numpy as np

# Upper bound (exclusive) for an int drawn from a Generator: any non-negative
# int below it is a valid seed for random.Random, default_rng and qmc, with room
# left for the small offsets some generators add.
_SEED_SPAN = 2**63 - 2**20

#: What ``seed=`` accepts where ``None`` means "fresh entropy".
SeedLike = int | np.integer | np.random.Generator | None

#: What ``seed=`` accepts where the default is a fixed integer, so results are
#: reproducible unless the caller asks otherwise.
IntSeedLike = int | np.integer | np.random.Generator


def normalize_seed(seed: object) -> int | None:
    """Return ``seed`` as a plain ``int`` (or ``None``).

    Accepts ``None``, any integer (Python or numpy), and a
    ``numpy.random.Generator``, from which one integer is drawn: the design is
    then reproducible from the generator's state, and calling twice with the
    same generator gives two different designs, as it would with any other use
    of a generator. Booleans, floats, strings and other objects raise
    ``TypeError``; a negative integer raises ``ValueError`` (numpy's generators
    refuse one, so it would otherwise fail inside numpy for some designs and be
    accepted by others).

    Examples
    --------
    >>> normalize_seed(np.int64(3))
    3
    >>> normalize_seed(None) is None
    True
    """
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)):
        raise TypeError(f"seed must be an integer, a numpy Generator or None, got {seed!r}")
    if isinstance(seed, numbers.Integral):
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {int(seed)}")
        return int(seed)
    if isinstance(seed, np.random.Generator):
        return int(seed.integers(0, _SEED_SPAN))
    raise TypeError(
        f"seed must be an integer, a numpy Generator or None, got {type(seed).__name__} {seed!r}"
    )
