"""302d (reported 2026-11-28): the test-data estimate's value was computed over
its test rows only, so it came out far below the others although its Dark
Number was the highest. Every estimate's D now applies to all labelled rows of
the other classes, so the values are proportional to the Dark Numbers; the
weighted selection uses the estimate's own probabilities where it has them and
the cross-trained model's for the other rows."""
from pathlib import Path

import numpy as np
import pytest

from JBGDarkNumberValue import _fallback_probabilities, _weights, add_values
from test_revision_301z_dark_number_value import _computed

ROOT = Path(__file__).resolve().parent.parent


def test_values_are_proportional_to_the_dark_numbers():
    ph, y, amount = _computed()
    table = add_values(ph.dark_numbers, probabilities=ph.dark_number_class_probabilities,
                       labels=y, values=amount)
    total = amount[y != 1].sum()
    for _, row in table.iterrows():
        if row["value"] is not None and not np.isnan(row["dark_number"]):
            assert row["value"] == pytest.approx(row["dark_number"] * total)


def test_the_weighted_selection_covers_every_row():
    ph, y, amount = _computed()
    probabilities = ph.dark_number_class_probabilities
    fallback = _fallback_probabilities(probabilities)
    assert fallback is probabilities["D_cv_full - Cross"]
    others = list(y.index[y != 1])
    weights = _weights(probabilities["D_cv_test - Cross"], fallback, 1, others)
    assert len(weights) == len(others) and not np.isnan(weights).any()
    test_rows = set(probabilities["D_cv_test - Cross"].index)
    own = probabilities["D_cv_test - Cross"][1]
    for position, row in enumerate(others):
        if row in test_rows:
            assert weights[position] == pytest.approx(own[row])     # its own where it has one
    table = add_values(ph.dark_numbers, probabilities=probabilities, labels=y, values=amount,
                       selection="weighted")
    first = table.iloc[0]
    assert "weighted" in first["value_how"] and first["value"] > 0


def test_the_guides():
    sv = " ".join((ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8").split())
    assert "Varje skattnings mörkertal gäller alla rader" in sv
