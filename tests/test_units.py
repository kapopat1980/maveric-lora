"""Unit tests: Unicode mapping, akshara segmentation, grapheme safety, statistics.
Synthetic inputs below test the code, they are not experimental data."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from maveric.gujarati import to_devanagari, akshara_spans, is_grapheme_safe
from maveric.tokenizer import akshara_cuts
from maveric import stats

def test_mapping():
    assert to_devanagari("ગુજરાતી") == "गुजराती"
    assert to_devanagari("પત્ર") == "पत्र"
    assert to_devanagari("૱") == "૱"            # rupee sign kept (exception)
    assert to_devanagari("abc 123") == "abc 123"

def test_aksharas():
    w = "છોક્રીએ"
    assert akshara_cuts(w) == [0, 2, 6, 7]       # છો | ક્રી | એ
    assert is_grapheme_safe("ક્ર") and not is_grapheme_safe("ોક") and not is_grapheme_safe("ક્")

def test_stats():
    rng = np.random.default_rng(0)
    a = rng.normal(0.6, 0.05, 200); b = a - 0.02 + rng.normal(0, 0.01, 200)
    m, lo, hi, _ = stats.paired_bootstrap_ci(a, b); assert lo < m < hi and lo > 0
    _, p = stats.wilcoxon(a, b); assert p < 1e-6
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    S = rng.normal(0, 1, (12, 4)) + np.array([0.0, 0.3, 0.6, 1.5])
    chi2, p, ranks, cd = stats.friedman_nemenyi(S)
    assert ranks.argmin() == 3 and abs(cd - 2.569 * np.sqrt(4 * 5 / (6 * 12))) < 1e-2

if __name__ == "__main__":
    test_mapping(); test_aksharas(); test_stats(); print("unit tests passed")
