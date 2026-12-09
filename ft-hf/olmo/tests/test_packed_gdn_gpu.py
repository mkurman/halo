"""Check adjacent-document isolation on the FLA-backed training path."""

import pytest
import torch

from model.configuration_olmicro import OlmicroConfig
from model.modeling_olmicro import OlmicroForCausalLM, ShortConvolution
from train_olmicro_1m_halo import _patch_olmicro_nope_and_1m_memory, _verify_nope_temp_scaling
from train_olmicro_sft import _register_olmicro_varlen_attn, _verify_zero_cross_doc_leakage

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_fla_packed_gdn_isolates_adjacent_documents_and_gradients():
    torch.manual_seed(2026)
    _register_olmicro_varlen_attn()
    config = OlmicroConfig(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"])
    config._attn_implementation = "olmicro_varlen_bf16"
    model = OlmicroForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)
    assert ShortConvolution is not None
    assert isinstance(model.model.layers[0].linear_attn.q_conv1d, ShortConvolution)
    _patch_olmicro_nope_and_1m_memory(model, attn_scale=0.15, floor_scale=65536, mlp_chunk=65536, gdn_seq_chunk=131072)
    _verify_zero_cross_doc_leakage(model, "cuda")
    _verify_nope_temp_scaling(model, "cuda")

    gdn = model.model.layers[0].linear_attn.train()
    x = torch.randn(1, 96, config.hidden_size, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    bounds = torch.tensor([0, 40, 43, 96], dtype=torch.int32, device="cuda")
    packed = gdn(x, cu_seq_lens_q=bounds)
    packed[:, 43:].float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[:, :43]).item() == 0
    assert torch.count_nonzero(x.grad[:, 43:]).item() > 0
