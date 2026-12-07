from copy import deepcopy

import torch

from src.models import CNNEncoder


def test_recomputation_preserves_gradients_and_batch_norm_buffers():
    torch.manual_seed(11)
    direct = CNNEncoder((4, 8, 16))
    recomputed = deepcopy(direct)
    recomputed.checkpoint_blocks = True
    image = torch.randn(2, 1, 32, 64)
    expected, actual = direct(image), recomputed(image)
    torch.testing.assert_close(expected, actual)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for reference, parameter in zip(direct.parameters(), recomputed.parameters()):
        torch.testing.assert_close(reference.grad, parameter.grad)
    for reference, buffer in zip(direct.buffers(), recomputed.buffers()):
        torch.testing.assert_close(reference, buffer, rtol=0, atol=0)
