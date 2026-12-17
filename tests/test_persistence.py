import torch

from countsampler.novel.losses.persistence import betti0_loss, hard_betti0, persistence


def _three_blobs():
    m = torch.zeros(32, 32)
    m[2:6, 2:6] = 1.0
    m[10:14, 10:14] = 0.9
    m[20:24, 3:8] = 0.8
    return m


def test_counts_blobs():
    assert hard_betti0(_three_blobs()) == 3
    p = persistence(_three_blobs())
    assert torch.allclose(p[:3], torch.tensor([1.0, 0.9, 0.8]))


def test_loss_pushes_extra_blob_down():
    m = _three_blobs().requires_grad_(True)
    betti0_loss(m[None], torch.tensor([2])).backward()
    assert m.grad[20, 3] > 0  # descent lowers the weakest blob's birth value
    assert m.grad[2, 2] <= 0  # and raises the kept ones


def test_zero_loss_at_target():
    m = _three_blobs()
    m[m > 0] = 1.0
    assert betti0_loss(m[None], torch.tensor([3])).item() == 0.0
