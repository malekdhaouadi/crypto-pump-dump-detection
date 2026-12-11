import numpy as np
import pytest
from pnd.eval import hr_at_k, hr_at_k_many, bootstrap_ci


def test_hr_at_k_hit():
    assert hr_at_k(np.array([0.1, 0.9, 0.3]), target_idx=1, k=1) == 1.0


def test_hr_at_k_miss():
    assert hr_at_k(np.array([0.1, 0.9, 0.3]), target_idx=0, k=1) == 0.0


def test_hr_at_k_many():
    events = [(np.array([0.9, 0.1]), 0), (np.array([0.9, 0.1]), 1)]
    assert hr_at_k_many(events, k=1) == 0.5


def test_bootstrap_ci():
    lo, hi = bootstrap_ci([0.2] * 50)
    assert lo == pytest.approx(0.2, abs=1e-9)
    assert hi == pytest.approx(0.2, abs=1e-9)
    assert lo <= 0.2 + 1e-9