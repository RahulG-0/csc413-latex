import torch

from src.models import ImageToLatex
from src.models.search import cached_search


def small_model(**kwargs):
    return ImageToLatex(24, d_model=16, encoder_channels=(4, 8, 16), decoder_layers=2,
                        num_heads=2, ffn_dim=32, dropout=0, encoder_self_attention=True,
                        **kwargs).eval()


def test_combined_pooling_keeps_detailed_grid_and_padded_columns():
    model = small_model(pool_sizes=((2, 2), (2, 2), (1, 2)), attention_row_pool=2)
    images = torch.randn(2, 1, 64, 64)
    valid = torch.arange(64).expand(2, -1) < torch.tensor([[64], [40]])
    with torch.no_grad():
        grid, padding = model.encode(images, valid)
    assert grid.shape == (2, 16 * 8, 16)
    assert not padding[0].any()
    assert torch.equal(padding[1].reshape(16, 8), (~valid[1, ::8]).expand(16, 8))


def test_cached_greedy_matches_reference_with_padding():
    torch.manual_seed(0)
    model = small_model(pool_sizes=((2, 2), (2, 2), (1, 2)), attention_row_pool=2)
    images = torch.randn(2, 1, 32, 64)
    valid = torch.arange(64).expand(2, -1) < torch.tensor([[64], [40]])
    expected = model.greedy_decode(images, 1, 2, 15, valid)
    actual = model.beam_decode(images, 1, 2, 1, 15, col_mask=valid)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_cached_beam_returns_finished_hypothesis_and_handles_empty_limit():
    model = small_model()
    with torch.no_grad():
        model.decoder.out.weight.zero_()
        model.decoder.out.bias.fill_(-15)
        model.decoder.out.bias[2] = 15
    images = torch.zeros(2, 1, 32, 32)
    ids = model.beam_decode(images, 1, 2, 4, 4)
    assert torch.equal(ids[:, 0], torch.full((2,), 2))
    assert model.beam_decode(images, 1, 2, 4, 0).shape == (2, 0)
