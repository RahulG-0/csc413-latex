import pytest
import torch

from src.models import CNNEncoder, GridPE1D, GridPE2D, ImageToLatex

PAD, BOS, EOS = 0, 1, 2
VOCAB = 50


def small_model(pe, conv_padding=True):
    return ImageToLatex(
        VOCAB, pe=pe, d_model=32, encoder_channels=(8, 16, 32),
        decoder_layers=2, num_heads=4, ffn_dim=64, dropout=0.0, pad_idx=PAD,
        conv_padding=conv_padding,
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


def test_1d_pe_uses_each_images_own_width():
    h, w, d = 3, 6, 16
    pe = GridPE1D()(torch.zeros(2, h, w, d), torch.tensor([6, 4]))
    alone = GridPE1D()(torch.zeros(1, h, 4, d))[0]  # the 4-wide image with no padding
    assert torch.equal(pe[1, :, :4], alone)  # row 1 starts at k = 1*4, not 1*6
    assert torch.equal(pe[0], GridPE1D()(torch.zeros(1, h, w, d))[0])


@pytest.mark.parametrize("pe", ["1d", "2d"])
def test_encoding_does_not_depend_on_batch_padding(pe):
    torch.manual_seed(0)
    model = small_model(pe).eval()
    img = torch.rand(1, 1, 64, 96)
    memory_alone, _ = model.encode(img, torch.ones(1, 96, dtype=torch.bool))
    # the same image padded with white to 160 px, next to a wider image
    padded = torch.ones(2, 1, 64, 160)
    padded[0, :, :, :96] = img[0]
    padded[1] = torch.rand(1, 64, 160)
    mask = torch.ones(2, 160, dtype=torch.bool)
    mask[0, 96:] = False
    memory_batch, key_padding = model.encode(padded, mask)
    gh = 8
    alone = memory_alone[0].reshape(gh, -1, memory_alone.shape[-1])
    batched = memory_batch[0].reshape(gh, -1, memory_batch.shape[-1])
    valid = int((~key_padding[0]).reshape(gh, -1)[0].sum())
    # Columns next to the padding see white pixels through the convs, so compare the
    # interior columns, whose receptive field lies inside the real image.
    cols = slice(0, valid - 3)
    assert torch.allclose(alone[:, cols], batched[:, cols], atol=1e-5)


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


def test_encoder_grid_shape_without_conv_padding():
    enc = CNNEncoder((64, 128, 256), conv_padding=False)
    out = enc(torch.zeros(2, 1, 64, 256))
    assert out.shape == (2, 4, 28, 256)  # valid convs shrink the grid (vs 8x32 padded)
    assert enc.min_input == 36


def test_conv_padding_does_not_change_param_count():
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(small_model("2d", True)) == n(small_model("2d", False))


def test_mask_matches_grid_without_padding():
    model = small_model("2d", conv_padding=False)
    imgs = torch.rand(2, 1, 64, 128)
    mask = torch.ones(2, 128, dtype=torch.bool)
    mask[1, 80:] = False
    memory, key_padding = model.encode(imgs, mask)
    assert key_padding.shape == memory.shape[:2]
    assert key_padding[0].sum() == 0 and key_padding[1].any()


def test_narrow_images_without_padding_do_not_crash():
    model = small_model("2d", conv_padding=False)
    imgs = torch.rand(2, 1, 64, 20)  # narrower than the 36 px minimum
    mask = torch.ones(2, 20, dtype=torch.bool)
    toks = torch.randint(3, VOCAB, (2, 5))
    logits = model(imgs, toks, mask)
    assert logits.shape == (2, 5, VOCAB) and torch.isfinite(logits).all()


def test_overfits_tiny_batch_without_conv_padding():
    torch.manual_seed(0)
    model = small_model("2d", conv_padding=False)
    imgs = torch.rand(4, 1, 48, 80)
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
