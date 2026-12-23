"""Shared handling of design bookkeeping columns and cell values.

The design generators tag their rows with columns that describe the design
rather than the operating conditions (run order, replicate, centre-point flag,
block or point-type label, split-plot whole-plot index, ...). The analysis
functions skip these when they infer the factors, and they read the
``is_center`` flag, which a spreadsheet or CSV round trip turns into text.
"""

from __future__ import annotations

import math

import numpy as np

#: Columns the design generators add that are not factors. ``block`` is the
#: block of a blocked factorial or the point type (``factorial``/``axial``/
#: ``center``) of a central composite design; ``whole_plot`` and
#: ``sub_replicate`` come from split-plot designs. Analysis functions leave
#: them out when they infer the factors (name a block explicitly to model it).
DESIGN_BOOKKEEPING_COLUMNS: frozenset[str] = frozenset(
    {"replicate", "run_order", "is_center", "block", "whole_plot", "sub_replicate"}
)

_TRUE = {"true", "t", "yes", "y", "1", "1.0"}
_FALSE = {"false", "f", "no", "n", "0", "0.0", ""}


def is_bookkeeping_column(name: object) -> bool:
    """True for a design bookkeeping column or a private ``_``-prefixed one."""
    return name in DESIGN_BOOKKEEPING_COLUMNS or str(name).startswith("_")


def parse_flag(value: object, column: str = "is_center") -> bool:
    """Read a boolean cell robustly.

    Accepts ``bool``/``numpy.bool_``, the numbers 0 and 1, ``None``/NaN/blank
    (False), and the strings true/false, t/f, yes/no, y/n, 1/0 in any case --
    so ``"False"`` read back from a CSV file is False, not truthy text.
    Anything else raises ``ValueError`` naming the column and the value.
    """
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        if math.isnan(f):
            return False
        if f in (0.0, 1.0):
            return f == 1.0
    elif isinstance(value, str):
        s = value.strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
    raise ValueError(
        f"column {column!r} holds {value!r}, which is not a boolean flag; "
        "use True/False, 1/0 or yes/no"
    )
