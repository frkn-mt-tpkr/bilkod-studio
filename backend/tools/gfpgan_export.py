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
    ckpt = torch.load(pth, map_location="cpu", weights_only=True)  # legacy format: mmap not supported
    key = "params_ema" if "params_ema" in ckpt else "params"
    net.load_state_dict(ckpt[key], strict=True)
    del ckpt
    import gc

    gc.collect()
    net.eval()
    model = _Wrapper(net).eval()
    dummy = torch.zeros(1, 3, 512, 512)
    out_path = Path(out)
    graph_tmp = out_path.with_suffix(".graph.tmp")
    data_name = out_path.name + ".data"
    data_path = out_path.with_name(data_name)

    # 1) Export the GRAPH ONLY (weights as inputs). Serializing a 340 MB model into one in-memory protobuf
    #    fails with "Could not allocate bytes object" on busy 8 GB PCs, so weights are written separately.
    torch.onnx.export(
        model,
        dummy,
        str(graph_tmp),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=False,
        export_params=False,
        keep_initializers_as_inputs=True,
        dynamo=False,
    )

    # 2) Stream every weight tensor straight to an external-data file (no extra in-memory copy) and turn the
    #    graph inputs into initializers pointing at it.
    import onnx
    from onnx import TensorProto

    m = onnx.load(str(graph_tmp))
    params = {k: v for k, v in model.state_dict(keep_vars=False).items()}
    keep_inputs = []
    offset = 0
    with open(data_path, "wb") as fh:
        for inp in m.graph.input:
            if inp.name == "input":
                keep_inputs.append(inp)
                continue
            if inp.name not in params:
                raise KeyError(f"graph input without weights: {inp.name}")
            arr = params[inp.name].detach().contiguous().float().numpy()
            arr.tofile(fh)
            length = arr.nbytes
            t = TensorProto()
            t.name = inp.name
            t.data_type = TensorProto.FLOAT
            t.dims.extend(arr.shape)
            t.data_location = TensorProto.EXTERNAL
            for key, val in (("location", data_name), ("offset", str(offset)), ("length", str(length))):
                e = t.external_data.add()
                e.key, e.value = key, val
            m.graph.initializer.append(t)
            offset += length
    del m.graph.input[:]
    m.graph.input.extend(keep_inputs)
    onnx.save(m, str(out_path))
    graph_tmp.unlink()
    print("OK", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
