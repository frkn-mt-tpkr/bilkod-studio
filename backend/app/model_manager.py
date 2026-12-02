"""Lightweight Real-ESRGAN v3 ONNX Super-Resolution loader and seamless tiled inference engine.

Designed specifically for low-VRAM GPUs (e.g. NVIDIA MX330 2GB) and CPU environments:
- Zero PyTorch dependency; uses `onnxruntime` natively.
- Uses bundled `realesr-general-x4v3.onnx` and `face_detection_yunet_2023mar.onnx` in `backend/models/`.
- Single-pass balanced separable 2D raised-cosine feather tiling + monotone source-neighborhood anti-ringing clamping.
"""

from __future__ import annotations

import os
import threading
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from .jobs import EnhanceCancelledError, SubProgress
from .vision_ops import (
    local_min_max_2d,
    resize_float_2d,
    resize_rgb_u8,
)

try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except ImportError:
    ort = None  # type: ignore
    HAS_ORT = False


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Real-ESRGAN tile edge (source px). Benchmarked on 4C/8T laptop CPU: 320px minimizes s/MP (~48 s/MP)
# while keeping per-tile activation RAM modest (~25 MB/tile).
TILE_SIZE = int(os.environ.get("LOKAL_SR_TILE", "320"))
TILE_OVERLAP = int(os.environ.get("LOKAL_SR_OVERLAP", "12"))
TILE_RF_PAD = int(os.environ.get("LOKAL_SR_RFPAD", "6"))
# Direct native Real-ESRGAN CPU compute budget (1.25 MP); larger photos automatically use Smart Proxy/Hybrid
# Real-ESRGAN (~1.05 MP neural pass + original high-frequency detail fusion) instead of disabling AI!
SR_MAX_SOURCE_PIXELS = int(float(os.environ.get("LOKAL_SR_MAX_MP", "1.25")) * 1_000_000)
SR_PROXY_TARGET_PIXELS = int(float(os.environ.get("LOKAL_SR_PROXY_MP", "1.05")) * 1_000_000)
_MIN_PROXY_BUDGET_PIXELS = 16_384
# Proxy/hybrid: the original's detail above the proxy's Nyquist is REAL information -> restore it at full gain
# (0.55 + bilinear previously made proxied photos softer than plain Lanczos). Light coring only removes JPEG fuzz.
PROXY_HF_GAIN = float(os.environ.get("LOKAL_SR_PROXY_HF_GAIN", "1.0"))
PROXY_HF_CORE = float(os.environ.get("LOKAL_SR_PROXY_HF_CORE", "1.2"))

# Prefer physical cores over hyperthreads for ONNX Conv2D GEMM (4 threads was ~1.67x faster than 8 on 4C/8T CPU)
_LOGICAL_CPUS = os.cpu_count() or 4
_DEFAULT_ORT_THREADS = max(2, _LOGICAL_CPUS // 2) if _LOGICAL_CPUS >= 6 else max(2, _LOGICAL_CPUS)
ORT_THREADS = int(os.environ.get("LOKAL_ORT_THREADS", str(_DEFAULT_ORT_THREADS)))

# Primary authentic Real-ESRGAN v3 general 4x ONNX model (4.64 MB SRVGGNetCompact, RGB [0,1])
REALESRGAN_X4_ONNX = (
    "realesr-general-x4v3.onnx",
    "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx",
)

YUNET_FACE_ONNX_URL = (
    "face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
)


def _raised_cosine_ramp_1d(length: int) -> np.ndarray:
    """C1-smooth symmetric raised-cosine ramp in (0, 1) where ramp[i] + ramp[-1-i] == 1.0."""
    if length <= 0:
        return np.empty(0, dtype=np.float32)
    t = (np.arange(length, dtype=np.float32) + 0.5) / float(length)
    return (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)


def _balanced_tile_ranges(length: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    """Partition `[0, length)` into balanced tiles of size `<= tile_size` with exact `overlap` between neighbors."""
    if length <= tile_size:
        return [(0, length)]
    ov = min(max(0, overlap), max(0, tile_size // 4))
    step_max = max(16, tile_size - ov)
    n = max(1, (length - ov + step_max - 1) // step_max)
    if n == 1:
        return [(0, length)]
    net = length - ov
    base, rem = divmod(net, n)
    ranges: list[tuple[int, int]] = []
    pos = 0
    for i in range(n):
        adv = base + (1 if i < rem else 0)
        ranges.append((pos, pos + adv + ov))
        pos += adv
    return ranges


def _extract_reflect_patch(arr: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Slice `[y0:y1, x0:x1]` from `arr`, reflect-padding ONLY edges that extend outside `[0, H) x [0, W)`."""
    h, w = arr.shape[:2]
    cy0, cy1 = max(0, y0), min(h, y1)
    cx0, cx1 = max(0, x0), min(w, x1)
    patch = arr[cy0:cy1, cx0:cx1]
    pt, pb = cy0 - y0, y1 - cy1
    pl, pr = cx0 - x0, x1 - cx1
    if pt or pb or pl or pr:
        mode = "reflect" if (patch.shape[0] > max(pt, pb) and patch.shape[1] > max(pl, pr)) else "edge"
        pad_spec = ((pt, pb), (pl, pr), (0, 0)) if arr.ndim == 3 else ((pt, pb), (pl, pr))
        patch = np.pad(patch, pad_spec, mode=mode)
    return patch


class ONNXSuperResManager:
    """Thread-safe manager for ONNX super-resolution models in `backend/models/`."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[str, object, bool]] = {}  # key -> (name, session, cpu_only)
        self._download_attempted = False

    def has_realesrgan(self) -> bool:
        if not HAS_ORT:
            return False
        self.maybe_download_lightweight_models(timeout=12.0)
        if not self.models_dir.exists():
            return False
        return any("realesr" in p.stem.lower() for p in self.models_dir.glob("*.onnx"))

    def realesr_fits(self, h: int, w: int) -> bool:
        """True when a source of `h x w` fits within the direct Real-ESRGAN CPU compute budget."""
        return int(h) * int(w) <= SR_MAX_SOURCE_PIXELS

    def realesr_can_proxy(self, h: int, w: int) -> bool:
        """True when a large source can run via Smart Budgeted Proxy/Hybrid Real-ESRGAN."""
        return SR_MAX_SOURCE_PIXELS >= _MIN_PROXY_BUDGET_PIXELS and int(h) * int(w) > SR_MAX_SOURCE_PIXELS

    def _discover_model_path(self, scale: int) -> Optional[tuple[Path, int]]:
        """Return `(onnx_path, native_model_scale)` prioritizing Real-ESRGAN v3 (`native_scale=4`)."""
        if not self.models_dir.exists():
            return None
        onnx_files = sorted(self.models_dir.glob("*.onnx"))
        if not onnx_files:
            return None

        # 1. Always prefer authentic Real-ESRGAN 4x model (supports outscale 1x, 2x, and 4x!)
        for p in onnx_files:
            low = p.stem.lower()
            if "realesr" in low:
                ns = 2 if ("x2" in low or "2x" in low) else 4
                return p, ns

        # 2. Fallback to exact scale tag (`x2`/`x4`)
        tag_a = f"x{scale}"
        tag_b = f"{scale}x"
        for p in onnx_files:
            low = p.stem.lower()
            if "face" in low or "yunet" in low:
                continue
            if tag_a in low or tag_b in low:
                return p, scale
        return None

    def maybe_download_lightweight_models(self, timeout: float = 12.0) -> None:
        """
        Download authentic Real-ESRGAN v3 (`realesr-general-x4v3.onnx`) and YuNet face detector ONNX
        into `backend/models/` if missing and online.
        """
        if self._download_attempted or not HAS_ORT:
            return
        if os.environ.get("LOKAL_OFFLINE_ONLY") == "1":
            self._download_attempted = True
            return

        with self._lock:
            if self._download_attempted:
                return
            self._download_attempted = True

            # 0. Primary: Authentic Real-ESRGAN v3 general 4x ONNX (4.64 MB)
            re_name, re_url = REALESRGAN_X4_ONNX
            re_target = self.models_dir / re_name
            if not re_target.exists():
                tmp_re = self.models_dir / f".{re_name}.tmp"
                try:
                    req = urllib.request.Request(re_url, headers={"User-Agent": "LokalStudyo/1.0"})
                    with urllib.request.urlopen(req, timeout=max(timeout, 25.0)) as resp:
                        re_data = resp.read(20 * 1024 * 1024)
                    if len(re_data) > 100_000:
                        tmp_re.write_bytes(re_data)
                        tmp_re.replace(re_target)
                except Exception:
                    try:
                        if tmp_re.exists():
                            tmp_re.unlink()
                    except OSError:
                        pass

            # 1. OpenCV YuNet face detection ONNX model (for OpenCV 5.x `FaceDetectorYN`)
            yunet_name, yunet_url = YUNET_FACE_ONNX_URL
            yunet_target = self.models_dir / yunet_name
            if not yunet_target.exists():
                tmp_yunet = self.models_dir / f".{yunet_name}.tmp"
                try:
                    req = urllib.request.Request(yunet_url, headers={"User-Agent": "LokalStudyo/1.0"})
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        ydata = resp.read(5 * 1024 * 1024)
                    if len(ydata) > 1024:
                        tmp_yunet.write_bytes(ydata)
                        tmp_yunet.replace(yunet_target)
                except Exception:
                    try:
                        if tmp_yunet.exists():
                            tmp_yunet.unlink()
                    except OSError:
                        pass

    def _create_session(self, model_path: Path, force_cpu: bool = False) -> Optional[object]:
        if not HAS_ORT:
            return None
        try:
            sess_opts = ort.SessionOptions()
            # Minimize peak virtual memory / commit charge on 2GB VRAM Windows systems
            sess_opts.enable_mem_pattern = False
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.intra_op_num_threads = ORT_THREADS

            # Default strictly to CPUExecutionProvider unless LOKAL_ORT_GPU=1 is explicitly set,
            # avoiding massive CUDA/DirectML DLL pagefile commit spikes on 2GB MX330 systems.
            use_gpu = (not force_cpu) and (os.environ.get("LOKAL_ORT_GPU") == "1")
            providers: list = []
            if use_gpu:
                available = ort.get_available_providers()
                if "CUDAExecutionProvider" in available:
                    providers.append(
                        (
                            "CUDAExecutionProvider",
                            {
                                "arena_extend_strategy": "kSameAsRequested",
                                "cudnn_conv_algo_search": "HEURISTIC",
                            },
                        )
                    )
                elif "DmlExecutionProvider" in available:
                    providers.append("DmlExecutionProvider")
            providers.append("CPUExecutionProvider")
            return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
        except Exception:
            if not force_cpu:
                return self._create_session(model_path, force_cpu=True)
            return None

    def get_session_and_native_scale(
        self, scale: int, force_cpu: bool = False
    ) -> Optional[tuple[str, object, int]]:
        if not HAS_ORT or scale not in (1, 2, 4):
            return None
        self.maybe_download_lightweight_models(timeout=12.0)

        with self._lock:
            discovered = self._discover_model_path(scale)
            if discovered is None:
                return None
            path, native_scale = discovered
            cache_key = f"{path.name}:{'cpu' if force_cpu else 'auto'}"
            cached = self._sessions.get(cache_key)
            if cached is not None:
                return cached[0], cached[1], native_scale

            sess = self._create_session(path, force_cpu=force_cpu)
            if sess is None:
                return None
            self._sessions[cache_key] = (path.name, sess, force_cpu)
            return path.name, sess, native_scale

    def get_session_for_scale(self, scale: int, force_cpu: bool = False) -> Optional[tuple[str, object]]:
        res = self.get_session_and_native_scale(scale, force_cpu=force_cpu)
        if res is None:
            return None
        return res[0], res[1]

    def list_loaded_or_available_models(self) -> list[str]:
        if HAS_ORT:
            self.maybe_download_lightweight_models(timeout=12.0)
        models: list[str] = []
        if HAS_ORT and self.models_dir.exists():
            for p in sorted(self.models_dir.glob("*.onnx")):
                models.append(p.name)
        models.append("guided-pyramid-lanczos4-v1 (offline-builtin)")
        return models

    def _infer_single_tile(
        self,
        session: object,
        tile_01: np.ndarray,
        out_scale: int,
        native_scale: int = 4,
        rf_pad: int = TILE_RF_PAD,
        pre_padded: bool = False,
    ) -> np.ndarray:
        """
        Run ONNX session on a single normalized float32 tile in [0, 1], shape (Ht, Wt, C).
        When `pre_padded=True`, `tile_01` already includes `rf_pad` real neighbor context pixels on all 4 sides
        (eliminating redundant self-reflection at interior tile borders).
        Supports Real-ESRGAN `--outscale` resampling when `native_scale != out_scale` (e.g. 4x -> 3x, 2x, 1x).
        """
        inp_meta = session.get_inputs()[0]  # type: ignore[attr-defined]
        out_meta = session.get_outputs()[0]  # type: ignore[attr-defined]
        inp_name = inp_meta.name
        out_name = out_meta.name
        is_fp16 = "float16" in (inp_meta.type or "")

        if pre_padded:
            padded_tile = tile_01
            th = tile_01.shape[0] - 2 * rf_pad
            tw = tile_01.shape[1] - 2 * rf_pad
        else:
            th, tw = tile_01.shape[:2]
            if rf_pad > 0:
                mode = "reflect" if (th > rf_pad and tw > rf_pad) else "edge"
                padded_tile = np.pad(tile_01, ((rf_pad, rf_pad), (rf_pad, rf_pad), (0, 0)), mode=mode)
            else:
                padded_tile = tile_01

        # Convert HWC -> contiguous NCHW
        nchw = np.ascontiguousarray(np.transpose(padded_tile, (2, 0, 1))[None, ...])
        feed = nchw.astype(np.float16 if is_fp16 else np.float32, copy=False)

        pred = session.run([out_name], {inp_name: feed})[0]  # type: ignore[attr-defined]
        pred_f32 = np.asarray(pred, dtype=np.float32)
        if pred_f32.ndim == 4:
            pred_hwc = np.transpose(pred_f32[0], (1, 2, 0))
        elif pred_f32.ndim == 3:
            pred_hwc = pred_f32[..., None]
        else:
            raise RuntimeError("Unexpected ONNX output tensor rank.")

        crop_m = rf_pad * native_scale
        pred_hwc = pred_hwc[crop_m : crop_m + th * native_scale, crop_m : crop_m + tw * native_scale]

        exp_native_h, exp_native_w = th * native_scale, tw * native_scale
        if pred_hwc.shape[0] != exp_native_h or pred_hwc.shape[1] != exp_native_w:
            raise RuntimeError("ONNX output tile dimensions do not match native scale.")

        pred_hwc = np.clip(pred_hwc, 0.0, 1.0)

        exp_h, exp_w = th * out_scale, tw * out_scale
        if native_scale != out_scale:
            # Official Real-ESRGAN `--outscale` downsampling from crisp 4x reconstruction to 3x, 2x, or 1x
            try:
                import cv2  # type: ignore

                pred_hwc = cv2.resize(pred_hwc, (exp_w, exp_h), interpolation=cv2.INTER_AREA)
                if pred_hwc.ndim == 2:
                    pred_hwc = pred_hwc[..., None]
            except ImportError:
                u8_tmp = np.clip(np.rint(pred_hwc * 255.0), 0, 255).astype(np.uint8)
                pred_hwc = resize_rgb_u8(u8_tmp, exp_w, exp_h, method="area").astype(np.float32) / 255.0

        return np.clip(pred_hwc, 0.0, 1.0)

    def _fuse_proxy_high_freq(
        self,
        sr_out: np.ndarray,
        orig_rgb: np.ndarray,
        proxy_in: np.ndarray,
        progress: Optional[SubProgress] = None,
    ) -> None:
        """
        Re-inject genuine high-frequency detail present in `orig_rgb` above `proxy_in`'s Nyquist frequency
        onto `sr_out` in-place, strip-by-strip (< 10 MB working RAM). Leaves blurry regions 100% Real-ESRGAN.
        """
        try:
            import cv2 as _cv2  # type: ignore
        except ImportError:
            _cv2 = None
        in_h, in_w = orig_rgb.shape[:2]
        up_h, up_w = sr_out.shape[:2]
        proxy_up_src = resize_rgb_u8(proxy_in, in_w, in_h, method="lanczos")
        hf_src = orig_rgb.astype(np.float32) - proxy_up_src.astype(np.float32)
        del proxy_up_src

        # Soft-core tiny quantization/sensor noise while keeping genuine fine text/hair/fabric detail
        hf2 = hf_src * hf_src
        hf_src *= hf2 / (hf2 + np.float32(PROXY_HF_CORE * PROXY_HF_CORE))
        np.clip(hf_src, -28.0, 28.0, out=hf_src)
        del hf2

        strip_out_h = 256
        scale_y = float(in_h) / float(up_h)
        for oy0 in range(0, up_h, strip_out_h):
            if progress is not None:
                progress.check_cancelled()
            oy1 = min(up_h, oy0 + strip_out_h)
            sh = oy1 - oy0
            sy0 = max(0, int(np.floor(oy0 * scale_y)) - 2)
            sy1 = min(in_h, int(np.ceil(oy1 * scale_y)) + 2)
            ext_out_h = max(sh, int(round((sy1 - sy0) / scale_y)))
            top_trim = max(0, min(ext_out_h - sh, oy0 - int(round(sy0 / scale_y))))
            dst = sr_out[oy0:oy1].astype(np.float32)
            for c in range(3):
                hf_band = np.ascontiguousarray(hf_src[sy0:sy1, :, c])
                if _cv2 is not None:
                    # Bicubic keeps the fine band crisp; bilinear smeared exactly the detail being restored.
                    hf_up = _cv2.resize(hf_band, (up_w, ext_out_h), interpolation=_cv2.INTER_CUBIC)
                else:
                    hf_up = resize_float_2d(hf_band, up_w, ext_out_h, bilinear=True)
                dst[..., c] += np.float32(PROXY_HF_GAIN) * hf_up[top_trim : top_trim + sh]
            sr_out[oy0:oy1] = np.clip(np.rint(dst), 0.0, 255.0).astype(np.uint8)

    def upscale_rgb(
        self,
        rgb_u8: np.ndarray,
        scale: int,
        progress: Optional[SubProgress] = None,
        allow_proxy: bool = True,
    ) -> Optional[tuple[np.ndarray, str]]:
        """
        Execute single-pass separable tiled ONNX super-resolution (Real-ESRGAN v3) for scale in {1, 2, 4}.
        For photos exceeding `SR_MAX_SOURCE_PIXELS` (when `SR_MAX_SOURCE_PIXELS >= 16384` and `allow_proxy=True`),
        automatically runs Smart Budgeted Proxy/Hybrid Real-ESRGAN (~1.05 MP neural pass + original high-freq fusion)
        so large HD/4K photos still receive crisp Real-ESRGAN detail in ~35-50s on CPU.
        """
        if not HAS_ORT or scale not in (1, 2, 4):
            return None

        entry = self.get_session_and_native_scale(scale)
        cascade_2x = False
        if entry is None and scale == 4:
            entry = self.get_session_and_native_scale(2)
            if entry is not None:
                cascade_2x = True

        if entry is None:
            return None

        model_name, session, native_scale = entry
        is_realesr = "realesr" in model_name.lower()
        in_h0, in_w0 = rgb_u8.shape[:2]

        use_proxy = False
        if is_realesr and not self.realesr_fits(in_h0, in_w0):
            if allow_proxy and self.realesr_can_proxy(in_h0, in_w0):
                use_proxy = True
            else:
                return None
        if scale == 1 and not is_realesr:
            return None

        def _execute_once(
            curr_rgb: np.ndarray,
            run_scale: int,
            tile_sz: int,
            ovlp: int,
            rf_pad: int,
            sess: object,
            sub_prog: Optional[SubProgress],
        ) -> np.ndarray:
            in_h, in_w = curr_rgb.shape[:2]
            th, tw = in_h * run_scale, in_w * run_scale

            # 3-channel RGB Real-ESRGAN ONNX model: single-pass balanced separable 2D raised-cosine tiling.
            # Eliminates triple-stacked padding (~44% less compute) and keeps overlap RAM < 5 MB!
            ys = _balanced_tile_ranges(in_h, tile_sz, ovlp)
            xs = _balanced_tile_ranges(in_w, tile_sz, ovlp)
            ny, nx = len(ys), len(xs)
            if sub_prog is not None:
                sub_prog.set_total(ny * nx)

            actual_ov_y = (ys[0][1] - ys[1][0]) if ny > 1 else 0
            actual_ov_x = (xs[0][1] - xs[1][0]) if nx > 1 else 0
            ov_ys = actual_ov_y * run_scale
            ov_xs = actual_ov_x * run_scale

            ramp_y = _raised_cosine_ramp_1d(ov_ys)[:, None, None] if ov_ys > 0 else None
            ramp_x = _raised_cosine_ramp_1d(ov_xs)[None, :, None] if ov_xs > 0 else None

            out_u8 = np.empty((th, tw, 3), dtype=np.uint8)
            prev_row_bot = np.empty((ov_ys, tw, 3), dtype=np.float32) if ov_ys > 0 else None
            curr_row_bot = np.empty((ov_ys, tw, 3), dtype=np.float32) if ov_ys > 0 else None

            ar_pad = 3
            for i, (y0, y1) in enumerate(ys):
                prev_right: Optional[np.ndarray] = None
                for j, (x0, x1) in enumerate(xs):
                    if sub_prog is not None:
                        sub_prog.check_cancelled()

                    patch_u8 = _extract_reflect_patch(curr_rgb, y0 - rf_pad, y1 + rf_pad, x0 - rf_pad, x1 + rf_pad)
                    tile_01 = patch_u8.astype(np.float32) * np.float32(1.0 / 255.0)
                    sr_tile = self._infer_single_tile(
                        sess,
                        tile_01,
                        out_scale=run_scale,
                        native_scale=native_scale,
                        rf_pad=rf_pad,
                        pre_padded=True,
                    )
                    sr_tile *= np.float32(255.0)

                    # 1) Exact separable horizontal raised-cosine feather blend
                    if j > 0 and ov_xs > 0 and prev_right is not None and ramp_x is not None:
                        sr_tile[:, :ov_xs] = prev_right * (1.0 - ramp_x) + sr_tile[:, :ov_xs] * ramp_x
                    if j < nx - 1 and ov_xs > 0:
                        prev_right = sr_tile[:, -ov_xs:].copy()
                        valid_w = sr_tile.shape[1] - ov_xs
                    else:
                        prev_right = None
                        valid_w = sr_tile.shape[1]
                    h_done = sr_tile[:, :valid_w]

                    # 2) Exact separable vertical raised-cosine feather blend
                    ox0 = x0 * run_scale
                    ox1 = ox0 + valid_w
                    if i > 0 and ov_ys > 0 and prev_row_bot is not None and ramp_y is not None:
                        h_done[:ov_ys, :] = prev_row_bot[:, ox0:ox1] * (1.0 - ramp_y) + h_done[:ov_ys, :] * ramp_y
                    if i < ny - 1 and ov_ys > 0 and curr_row_bot is not None:
                        curr_row_bot[:, ox0:ox1] = h_done[-ov_ys:, :]
                        valid_h = h_done.shape[0] - ov_ys
                    else:
                        valid_h = h_done.shape[0]
                    final_patch = h_done[:valid_h, :]

                    # 3) Wide 5x5 source-range anti-ringing clamp (+6.5 headroom) on just this finalized patch
                    oy0 = y0 * run_scale
                    oy1 = oy0 + valid_h
                    fy0, fy1 = y0, oy1 // run_scale
                    fx0, fx1 = x0, ox1 // run_scale
                    src_ar = _extract_reflect_patch(
                        curr_rgb, fy0 - ar_pad, fy1 + ar_pad, fx0 - ar_pad, fx1 + ar_pad
                    ).astype(np.float32)
                    ar_out_h = src_ar.shape[0] * run_scale
                    ar_out_w = src_ar.shape[1] * run_scale
                    ar_m = ar_pad * run_scale
                    for c in range(3):
                        cmin, cmax = local_min_max_2d(src_ar[..., c], radius=2)
                        up_cmin = (
                            resize_float_2d(cmin, ar_out_w, ar_out_h, bilinear=True)[
                                ar_m : ar_m + valid_h, ar_m : ar_m + valid_w
                            ]
                            - 6.5
                        )
                        up_cmax = (
                            resize_float_2d(cmax, ar_out_w, ar_out_h, bilinear=True)[
                                ar_m : ar_m + valid_h, ar_m : ar_m + valid_w
                            ]
                            + 6.5
                        )
                        final_patch[..., c] = np.clip(final_patch[..., c], up_cmin, up_cmax)

                    out_u8[oy0:oy1, ox0:ox1] = np.clip(np.rint(final_patch), 0.0, 255.0).astype(np.uint8)
                    del patch_u8, tile_01, sr_tile, src_ar
                    if sub_prog is not None:
                        sub_prog.step()

                if ov_ys > 0:
                    prev_row_bot, curr_row_bot = curr_row_bot, prev_row_bot

            return out_u8

        def _run_pipeline(tile_sz: int, ovlp: int, rf_pad: int, sess: object) -> tuple[np.ndarray, str]:
            if use_proxy:
                up_h, up_w = in_h0 * scale, in_w0 * scale
                proxy_budget = min(int(SR_MAX_SOURCE_PIXELS * 0.88), SR_PROXY_TARGET_PIXELS)
                proxy_budget = max(_MIN_PROXY_BUDGET_PIXELS // 2, proxy_budget)
                ratio = float(np.sqrt(float(proxy_budget) / float(in_h0 * in_w0)))
                pw = max(64, int(round(in_w0 * ratio)) & ~1)
                ph = max(64, int(round(in_h0 * ratio)) & ~1)
                pw = min(pw, in_w0)
                ph = min(ph, in_h0)

                proxy_in = resize_rgb_u8(rgb_u8, pw, ph, method="area")
                if up_w <= pw * 2 and up_h <= ph * 2:
                    proxy_out_scale = 2
                elif up_w <= pw * 3 and up_h <= ph * 3:
                    proxy_out_scale = 3
                else:
                    proxy_out_scale = 4

                proxy_sr = _execute_once(proxy_in, proxy_out_scale, tile_sz, ovlp, rf_pad, sess, progress)
                if progress is not None:
                    progress.check_cancelled()

                if proxy_sr.shape[1] == up_w and proxy_sr.shape[0] == up_h:
                    sr_out = proxy_sr
                else:
                    rs_method = "area" if proxy_sr.shape[1] > up_w else "lanczos"
                    sr_out = resize_rgb_u8(proxy_sr, up_w, up_h, method=rs_method)
                    del proxy_sr

                if in_w0 > pw and up_w >= in_w0:
                    self._fuse_proxy_high_freq(sr_out, rgb_u8, proxy_in, progress=progress)
                del proxy_in
                return sr_out, f"onnx-proxy-hybrid:{model_name}"

            run_scale = 2 if cascade_2x else scale
            out = _execute_once(rgb_u8, run_scale, tile_sz, ovlp, rf_pad, sess, progress)
            if cascade_2x:
                out = _execute_once(out, run_scale, tile_sz, ovlp, rf_pad, sess, progress)
            return out, f"onnx-tiled:{model_name}"

        try:
            return _run_pipeline(tile_sz=TILE_SIZE, ovlp=TILE_OVERLAP, rf_pad=TILE_RF_PAD, sess=session)
        except EnhanceCancelledError:
            raise
        except Exception:
            cpu_entry = self.get_session_and_native_scale(2 if cascade_2x else scale, force_cpu=True)
            if cpu_entry is None:
                return None
            try:
                _, cpu_sess, _ = cpu_entry
                out, tag = _run_pipeline(tile_sz=192, ovlp=TILE_OVERLAP, rf_pad=TILE_RF_PAD, sess=cpu_sess)
                return out, tag.replace("onnx-", "onnx-cpu-", 1)
            except EnhanceCancelledError:
                raise
            except Exception:
                return None


onnx_manager = ONNXSuperResManager()
