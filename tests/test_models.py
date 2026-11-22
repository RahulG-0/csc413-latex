import pytest
import torch

from src.models import CNNEncoder, GridPE1D, GridPE2D, ImageToLatex

PAD, BOS, EOS = 0, 1, 2
VOCAB = 50


def small_model(pe):
    return ImageToLatex(
        VOCAB, pe=pe, d_model=32, encoder_channels=(8, 16, 32),
        decoder_layers=2, num_heads=4, ffn_dim=64, dropout=0.0, pad_idx=PAD,
    )


def test_encoder_grid_shape():
    enc = CNNEncoder((64, 128, 256))
    out = enc(torch.zeros(2, 1, 64, 256))
    assert out.shape == (2, 8, 32, 256)


def test_pe_output_shapes_identical():
    grid = torch.zeros(2, 8, 32, 256)
    assert GridPE1D()(grid).shape == GridPE2D()(grid).shape == grid.shape


def test_2d_pe_structure():
    pe = GridPE2D()(torch.zeros(1, 8, 32, 256))[0]
    # same column -> identical column half; same row -> identical row half
    assert torch.equal(pe[0, 5, 128:], pe[3, 5, 128:])
    assert torch.equal(pe[2, 0, :128], pe[2, 9, :128])
    assert not torch.equal(pe[0, 5, :128], pe[3, 5, :128])


def test_1d_pe_vertical_neighbours_are_W_apart():
    h, w, d = 3, 4, 16
    pe = GridPE1D()(torch.zeros(1, h, w, d))[0]
    flat = pe.reshape(h * w, d)
    assert torch.equal(pe[1, 1], flat[1 * w + 1])  # index k = i*W + j
    assert torch.equal(pe[0, 1], flat[1])


def test_param_counts_identical():
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(small_model("1d")) == n(small_model("2d"))


@pytest.mark.parametrize("pe", ["1d", "2d"])
def test_forward_and_decode(pe):
    model = small_model(pe)
    imgs = torch.rand(2, 1, 64, 128)
    mask = torch.ones(2, 128, dtype=torch.bool)
    mask[1, 96:] = False  # second image padded
    toks = torch.randint(3, VOCAB, (2, 7))
    logits = model(imgs, toks, mask)
    assert logits.shape == (2, 7, VOCAB)
    out = model.greedy_decode(imgs, BOS, EOS, max_len=5, col_mask=mask)
    assert out.shape[0] == 2 and out.shape[1] <= 5


@pytest.mark.parametrize("pe", ["1d", "2d"])
def test_overfits_tiny_batch(pe):
    torch.manual_seed(0)
    model = small_model(pe)
    imgs = torch.rand(4, 1, 32, 64)
    seqs = torch.randint(3, VOCAB, (4, 6))
    inp = torch.cat([torch.full((4, 1), BOS), seqs], 1)
    tgt = torch.cat([seqs, torch.full((4, 1), EOS)], 1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD)
    first = last = None
    for step in range(150):
        loss = loss_fn(model(imgs, inp).reshape(-1, VOCAB), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if step == 0 else first
        last = loss.item()
    assert last < 0.3 * first
