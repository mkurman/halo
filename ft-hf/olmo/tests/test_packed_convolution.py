"""Regression tests for the PyTorch short-convolution fallback on packed rows."""

import pytest
import torch

from model.modeling_olmicro import OlmicroShortConvolution


def test_adjacent_documents_match_standalone_and_do_not_share_gradients():
    conv = OlmicroShortConvolution(hidden_size=2, kernel_size=4)
    with torch.no_grad():
        conv.weight.fill_(1.0)

    x = torch.ones(1, 13, 2, requires_grad=True)
    bounds = torch.tensor([0, 5, 6, 13], dtype=torch.int32)
    doc_c = x[:, 6:]
    packed, state = conv(x, cu_seqlens=bounds)
    solo, _ = conv(doc_c)
    assert state is None
    torch.testing.assert_close(packed[:, 6:], solo, atol=0, rtol=0)

    packed[:, 6:].sum().backward()
    assert torch.count_nonzero(x.grad[:, :6]).item() == 0
    assert torch.count_nonzero(x.grad[:, 6:]).item() > 0


def test_packed_convolution_rejects_decode_cache():
    conv = OlmicroShortConvolution(hidden_size=2, kernel_size=4)
    with pytest.raises(ValueError, match="decode cache"):
        conv(torch.zeros(1, 4, 2), cu_seqlens=torch.tensor([0, 2, 4]), output_final_state=True)
