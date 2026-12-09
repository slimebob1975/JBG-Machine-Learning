"""301z (asked 2026-11-27): the value of a Dark Number, for instance the money
hidden in undetected fraud.

Agreed 2026-11-27, from the user's PoC (sim_refund_money_pandas.py):

- Each Dark Number D gets its own value estimate. D is the share of the rows
  of the other classes that are really hidden target rows, so the population is
  all the labelled rows whose class is not the target (all the other class
  values together), the same for every estimate (302d): each estimate's D is
  applied to the whole register, whatever rows it was estimated from.
- Hidden rows are chosen either uniformly, each other row with probability D
  (the PoC), or weighted by the model's probability of the target class, scaled
  so the expected number of hidden rows is still D times the population
  (``selection``).
- The value is the SUM of the hidden rows' values, or their AVERAGE
  (``method``), given as mean and standard deviation; the table shows the bounds
  mean minus and plus one standard deviation.
- Exact where possible: a SUM over all rows has an exact mean and spread
  (sum of p_i x_i and the square root of the sum of p_i (1 - p_i) x_i^2). An
  AVERAGE (a random number of hidden rows) and a sample of fewer rows than the
  population are sampled ``iterations`` times; a sample of ``sample_rows`` rows
  is drawn without replacement and scaled up to the whole population.
- Missing values count as 0 in a SUM and are left out of an AVERAGE.
- 303t (agreed 2026-12-09): a share of the value counted, 0-100 % (default
  100 %), such as the share of an amount found to be paid in error. A hidden
  case's share can never be seen, so it is one assumed constant, typed into the
  configuration: best the amount-weighted share of the known cases (their
  total share amount divided by their total amount), which keeps the link
  between amount and share for an amount mix like theirs, whatever the shares'
  distribution. A constant scales every sample alike, so the mean, the
  standard deviation and both bounds are multiplied by it afterwards, with the
  same result as scaling each value first. No spread of the share is modelled:
  the shares' shape is unknown and their link to the amount would be lost
  (agreed 2026-12-09; empirical sampling is in the BACKLOG). Below 100 %
  "Value found as" says so.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

METHODS = ("sum", "average")
SELECTIONS = ("uniform", "weighted")
ITERATIONS_DEFAULT = 1000
COLUMNS = ("value", "value_sd", "value_low", "value_high", "value_how")
COUNTED_PREFIX = "counted:"         # 303t: in "Value found as", below 100 %


def numbers_from(values: pd.Series) -> pd.Series:
    """302b: numbers from a column as read: numbers stay numbers; text such as
    "1 234,50" (spaces as thousands separators, a decimal comma) is read as
    written in Swedish files; anything else is missing."""
    numbers = pd.to_numeric(values, errors="coerce")
    text = values[numbers.isna() & values.notna()].astype(str).str.strip()
    if len(text):
        cleaned = text.str.replace(r"[\s\u00a0]", "", regex=True)
        cleaned = cleaned.where(cleaned.str.contains(r"\.", regex=True),
                                cleaned.str.replace(",", ".", regex=False))
        numbers.loc[text.index] = pd.to_numeric(cleaned, errors="coerce")
    return numbers


def chances(share: float, weights: np.ndarray | None, rows: int) -> np.ndarray:
    """Each row's chance of being hidden: ``share`` for all (uniform), or in
    proportion to ``weights``, scaled so they add up to ``share * rows`` and
    capped at 1 (what a capped row loses goes to the others)."""
    share = min(max(float(share), 0.0), 1.0)
    if weights is None or rows == 0:
        return np.full(rows, share)
    weights = np.clip(np.nan_to_num(np.asarray(weights, dtype=float)), 0.0, None)
    total = share * rows
    if total <= 0 or weights.sum() <= 0:
        return np.full(rows, share)
    p = np.zeros(rows)
    free = np.ones(rows, dtype=bool)
    left = total
    for _ in range(50):
        scale = left / weights[free].sum() if weights[free].sum() > 0 else 0.0
        p[free] = weights[free] * scale
        over = free & (p > 1.0)
        if not over.any():
            break
        p[over] = 1.0
        free &= ~over
        left = total - p[~free].sum()
        if left <= 0 or not free.any():
            break
    p = np.clip(p, 0.0, 1.0)
    # Rows the model gives no chance at all cannot carry the share; when the
    # others cannot carry all of it, the rest is spread evenly over the rows
    # not yet at 1, so the chances still add up to share * rows.
    short = total - p.sum()
    for _ in range(50):
        room = p < 1.0
        if short <= 1e-9 or not room.any():
            break
        p[room] = np.minimum(1.0, p[room] + short / room.sum())
        short = total - p.sum()
    return p


def estimate(values: np.ndarray, p: np.ndarray, *, method: str, sample_rows: int | None,
             iterations: int, rng: np.random.Generator) -> tuple[float | None, float | None, str]:
    """Mean and standard deviation of the hidden rows' SUM or AVERAGE, and how
    they were found ("exact" or "sampled")."""
    rows = len(values)
    if rows == 0:
        return None, None, ""
    filled = np.nan_to_num(values, nan=0.0)
    whole = sample_rows is None or sample_rows >= rows
    if method == "sum" and whole:
        mean = float(np.sum(p * filled))
        sd = float(math.sqrt(max(np.sum(p * (1.0 - p) * filled ** 2), 0.0)))
        return mean, sd, "exact"
    found = []
    for _ in range(int(iterations)):
        if whole:
            chosen = np.arange(rows)
            scale = 1.0
        else:
            chosen = rng.choice(rows, size=int(sample_rows), replace=False)
            scale = rows / int(sample_rows)
        hidden = chosen[rng.random(len(chosen)) < p[chosen]]
        if method == "sum":
            found.append(float(np.sum(filled[hidden])) * scale)
        else:
            known = values[hidden]
            known = known[~np.isnan(known)]
            if len(known):
                found.append(float(np.mean(known)))
    if not found:
        return None, None, "sampled"
    found = np.asarray(found)
    return float(found.mean()), float(found.std(ddof=1)) if len(found) > 1 else 0.0, "sampled"


def _fallback_probabilities(probabilities: dict):
    """302d: probabilities for the rows an estimate lacks (the test-data
    estimate has only its test rows): the cross-trained model's, which cover
    all rows, else the estimate with the most rows."""
    frames = [(name, frame) for name, frame in (probabilities or {}).items() if frame is not None]
    if not frames:
        return None
    for name, frame in frames:
        if str(name).startswith("D_cv_full"):
            return frame
    return max(frames, key=lambda item: len(item[1]))[1]


def _weights(frame, fallback, target, rows):
    """302d: each row's probability of the target class: the estimate's own
    where it has one, else the fallback's, else the median of the others."""
    def column_of(table):
        if table is None:
            return None
        found = next((c for c in table.columns if str(c) == str(target)), None)
        return table[found] if found is not None else None
    own, other = column_of(frame), column_of(fallback)
    if own is None and other is None:
        return None
    weights = pd.Series(np.nan, index=pd.Index(rows))
    if own is not None:
        weights = weights.fillna(own.reindex(weights.index))
    if other is not None:
        weights = weights.fillna(other.reindex(weights.index))
    if weights.isna().all():
        return None
    return weights.fillna(weights.median()).to_numpy(dtype=float)


def add_values(dark_numbers: pd.DataFrame, *, probabilities: dict, labels: pd.Series,
               values: pd.Series, method: str = "sum", selection: str = "uniform",
               sample_rows: int | None = None, iterations: int = ITERATIONS_DEFAULT,
               random_state: int = 42, counted: float = 100.0) -> pd.DataFrame:
    """The Dark Number table with the value columns added on the right: the
    mean, its standard deviation, the bounds mean -/+ one standard deviation, and
    how it was found. A row without a usable D, or whose estimate has no rows,
    gets empty values."""
    if dark_numbers is None or dark_numbers.empty:
        return dark_numbers
    if method not in METHODS or selection not in SELECTIONS:
        raise ValueError("unknown Dark Number value method or selection")
    counted = float(100.0 if counted is None else counted)
    if not 0.0 <= counted <= 100.0:
        raise ValueError("the share of the value counted must lie between 0 and 100 %")
    factor = counted / 100.0
    table = dark_numbers.copy()
    numbers = pd.to_numeric(values, errors="coerce")
    names = table["Model type"].replace("", np.nan).ffill() if "Model type" in table \
        else pd.Series([""] * len(table), index=table.index)
    rng = np.random.default_rng(random_state)
    fallback = _fallback_probabilities(probabilities)
    found = {key: [] for key in COLUMNS}
    for position in range(len(table)):
        row = table.iloc[position]
        name = names.iloc[position]
        target = row.get("target")
        share = pd.to_numeric(pd.Series([row.get("dark_number")]), errors="coerce").iloc[0]
        frame = probabilities.get(name)
        # 302d (reported 2026-11-28): every estimate's D applies to the whole
        # register, so the population is all labelled rows of the other
        # classes, also for the test-data estimate (whose D comes from its test
        # rows only); the values are then proportional to the Dark Numbers.
        others = [i for i in labels.index if str(labels.loc[i]) != str(target)]
        mean = sd = None
        how = ""
        if others and share is not None and not pd.isna(share) and 0.0 <= share <= 1.0:
            x = numbers.reindex(others).to_numpy(dtype=float)
            weights = None
            how_selection = "uniform"
            if selection == "weighted":
                row_weights = _weights(frame, fallback, target, others)
                if row_weights is not None:
                    weights = row_weights
                    how_selection = "weighted"
            p = chances(share, weights, len(others))
            mean, sd, how = estimate(x, p, method=method, sample_rows=sample_rows,
                                     iterations=iterations, rng=rng)
            how = f"{method}, {how_selection}, {how}" if how else ""
            if mean is not None and factor != 1.0:                           # 303t
                mean, sd = mean * factor, (None if sd is None else sd * factor)
                how += f", {COUNTED_PREFIX}{counted:g}"
        found["value"].append(mean)
        found["value_sd"].append(sd)
        found["value_low"].append(None if mean is None or sd is None else mean - sd)
        found["value_high"].append(None if mean is None or sd is None else mean + sd)
        found["value_how"].append(how)
    for key in COLUMNS:
        table[key] = found[key]
    return table
