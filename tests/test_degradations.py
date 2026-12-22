

def test_modality_zero_blanks_but_keeps_the_input() -> None:
    import torch

    from src.degradations import ModalityZero

    b = {"optical": torch.randn(2, 12, 8, 8) + 3, "sar": torch.randn(2, 2, 8, 8)}
    g = torch.Generator().manual_seed(0)
    out = ModalityZero("optical")(b, 1.0, g)
    assert torch.equal(out["optical"], torch.zeros(2, 12, 8, 8)) and out["sar"] is b["sar"]
    assert torch.equal(ModalityZero("optical")(b, 0.0, g)["optical"], b["optical"])
