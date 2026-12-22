"""Stage 0 E1: the threshold-free macro-mAP next to macro-F1."""
import torch

from src.evaluate import FIELDNAMES
from src.models import make_metrics


def test_map_macro_ignores_the_threshold_but_f1_does_not() -> None:
    # A perfect ranking whose logits all sit below the 0.5 decision threshold.
    labels = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]])
    logits = torch.tensor([[-1.0, -4.0], [-4.0, -1.0], [-0.5, -3.0], [-3.0, -0.5]])
    m = make_metrics(2, threshold=0.5)
    m.update(logits, labels)
    out = m.compute()
    assert float(out["map_macro"]) == 1.0
    assert float(out["f1_macro"]) == 0.0  # sigmoid(-0.5) < 0.5: no positives predicted


def test_map_macro_is_a_results_column() -> None:
    assert "map_macro" in FIELDNAMES
