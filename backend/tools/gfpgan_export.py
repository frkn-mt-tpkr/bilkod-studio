"""
One-time converter: official TencentARC GFPGANv1.4.pth  ->  backend/models/gfpgan_1.4.onnx

Runs in a temporary, separate Python environment that has PyTorch (CPU). Bilkod Studio itself never needs
PyTorch: after conversion the temporary environment and the .pth file are deleted by the app.

Usage: python gfpgan_export.py <GFPGANv1.4.pth> <out.onnx>
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gfpgan_arch import GFPGANv1Clean  # noqa: E402


class _Wrapper(torch.nn.Module):
    """Deterministic image-in / image-out wrapper (official inference: return_rgb=False, take [0])."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x, return_rgb=False, randomize_noise=False)[0]


def main(pth: str, out: str) -> None:
    torch.set_grad_enabled(False)
    # Same constructor arguments as the official GFPGANer for model version 1.4 ("clean" arch)
    net = GFPGANv1Clean(
        out_size=512,
        num_style_feat=512,
        channel_multiplier=2,
        decoder_load_path=None,
        fix_decoder=False,
        num_mlp=8,
        input_is_latent=True,
        different_w=True,
        narrow=1,
        sft_half=True,
    )
    ckpt = torch.load(pth, map_location="cpu", weights_only=True)
    key = "params_ema" if "params_ema" in ckpt else "params"
    net.load_state_dict(ckpt[key], strict=True)
    del ckpt
    net.eval()
    model = _Wrapper(net).eval()
    dummy = torch.zeros(1, 3, 512, 512)
    tmp = Path(out).with_suffix(".onnx.tmp")
    torch.onnx.export(
        model,
        dummy,
        str(tmp),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    tmp.replace(out)
    print("OK", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
