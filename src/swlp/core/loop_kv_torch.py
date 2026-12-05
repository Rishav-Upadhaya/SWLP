"""PyTorch Loop Transformer gates, Two-Bank Hybrid KV cache, and multi-pass helpers.

Implements the PyTorch / MPS runtime components for Loop Transformers in SWLP:
1. ``TorchDampGate`` & ``LoopGateBundle`` (``load_torch_loop_gates``):
   GLM-5.4 per-token sigmoid damping gates ``x + sigmoid(Linear(RMSNorm(x))) * (h - x)``
   and optional Huginn-style ``Linear(2d, d)`` input injection adapters, loaded
   from ``<shard_dir>/loop.safetensors`` or ``--loop-adapter``.
2. ``LoopTwoBankCache`` (subclassing ``transformers.cache_utils.DynamicCache``):
   - Non-looped layers preserve standard HF layer behavior (``DynamicLayer``,
     ``DynamicSlidingWindowLayer``, ``LinearAttentionLayer``, ``DynamicIndexedLayer``).
   - Looped attention layers use ``LoopTwoBankLayer`` supporting ``shared``
     (``stash-last`` zero-extra-KV sub-stepping), ``hybrid-disjoint``,
     ``hybrid-overlap``, ``hybrid-overlap-debias`` (``-ln 2``), and ``full``
     per-pass KV modes, with ``swa_window + 32`` Bank-2 rollback headroom for
     lossless speculative decoding ``.crop()`` across window boundaries.
   - Looped Gated-DeltaNet linear-attention layers use ``LoopLinearAttentionLayer``
     (per-pass independent ``conv_states`` / ``recurrent_states`` planes in
     ``block``/``native`` mode) plus ``snapshot_linear_layer`` /
     ``restore_linear_layer`` in ``layer``-mode.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers.cache_utils import (
    DynamicCache,
    DynamicIndexedLayer,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    LinearAttentionCacheLayerMixin,
    LinearAttentionLayer,
)

from .kv_cache import KVCacheManager
from .loop_spec import (
    LOOP_SHARD_FILENAME,
    LoopSpec,
    StepSpec,
    apply_damped_euler_step,
    detect_native_loop_config,
    parse_layer_set,
    parse_layer_span,
    resolve_loop_spec,
    rk_stage_coeffs,
)

LOGGER = logging.getLogger(__name__)


# ── Speculative rollback headroom on Bank 2 SWA ──────────────────────────────

_BANK2_ROLLBACK_HEADROOM = 32


# ── TorchDampGate & LoopGateBundle ───────────────────────────────────────────


class _GateRMSNorm(nn.Module):
    """FP32-accumulated RMSNorm matching GLM / Llama conventions."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f32 * torch.rsqrt(var + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class TorchDampGate(nn.Module):
    """GLM-5.4 per-token sigmoid damping gate:

    ``beta = sigmoid(Linear(RMSNorm(x)))``, ``x_next = x + beta * (h - x)``.
    Supports scalar ``[B, S, 1]`` or channel-wise ``[B, S, d]`` gate projections.
    """

    def __init__(
        self,
        hidden_size: int,
        out_features: int = 1,
        *,
        bias: bool = False,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.out_features = out_features
        self.norm = _GateRMSNorm(hidden_size, eps=eps)
        self.proj = nn.Linear(hidden_size, out_features, bias=bias)

    def compute_beta(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x).to(self.proj.weight.dtype)
        return torch.sigmoid(self.proj(normed)).to(x.dtype)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        beta = self.compute_beta(x)
        return x + beta * (h - x)


class LoopGateBundle(nn.Module):
    """Container of per-pass ``TorchDampGate``s and optional Huginn ``Linear(2d, d)`` adapter."""

    def __init__(
        self,
        gates: dict[int, TorchDampGate] | None = None,
        input_adapter: nn.Linear | None = None,
        source_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.gates = nn.ModuleDict(
            {str(k): v for k, v in (gates or {}).items()}
        )
        self.input_adapter = input_adapter
        self.source_path = source_path

    @property
    def has_input_adapter(self) -> bool:
        return self.input_adapter is not None

    def has_any_gate(self) -> bool:
        return len(self.gates) > 0

    def has_gate(self, pass_idx: int) -> bool:
        return str(pass_idx) in self.gates

    def apply_gate(
        self, pass_idx: int, x: torch.Tensor, h: torch.Tensor
    ) -> torch.Tensor:
        key = str(pass_idx)
        if key not in self.gates:
            return h
        return self.gates[key](x, h)

    def apply_input_adapter(
        self, recurrent_state: torch.Tensor, prelude_anchor: torch.Tensor
    ) -> torch.Tensor:
        if self.input_adapter is None:
            return recurrent_state
        cat = torch.cat([recurrent_state, prelude_anchor], dim=-1).to(
            self.input_adapter.weight.dtype
        )
        return self.input_adapter(cat).to(recurrent_state.dtype)


def _strip_prefix(key: str) -> str:
    for prefix in ("model.language_model.", "language_model.", "model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_torch_loop_gates(
    loop_spec: LoopSpec,
    *,
    shard_dir: str | Path | None = None,
    hidden_size: int = 0,
    rms_norm_eps: float = 1e-5,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> LoopGateBundle | None:
    """Load ``loop.safetensors`` (or ``loop_spec.adapter_path``) into a ``LoopGateBundle``.

    Supports both 0-indexed (``damp_gate.0.*``, ``gates.0.*``) and GLM-5.4
    1-indexed (``damp_gate_1.*``, ``damp_gate_2.*``) gate weight conventions,
    plus Huginn ``adapter.weight`` / ``core_adapter.weight`` ``Linear(2d, d)``.
    Returns ``None`` if no sidecar file exists (unless ``loop_spec.adapter_path``
    was explicitly provided and is missing, which raises ``FileNotFoundError``).
    """
    from safetensors.torch import load_file

    path: Path | None = None
    if loop_spec.adapter_path is not None:
        path = Path(loop_spec.adapter_path)
        if not path.is_file():
            raise FileNotFoundError(f"Loop adapter file not found: {path}")
    elif shard_dir is not None:
        candidate = Path(shard_dir) / LOOP_SHARD_FILENAME
        if candidate.is_file():
            path = candidate

    if path is None:
        return None

    raw_tensors = load_file(str(path), device="cpu")
    tensors = {_strip_prefix(k): v for k, v in raw_tensors.items()}

    # Parse input adapter (Huginn style Linear(2d, d))
    input_adapter: nn.Linear | None = None
    for adapter_prefix in ("adapter", "core_adapter", "input_adapter"):
        w_key = f"{adapter_prefix}.weight"
        if w_key in tensors and tensors[w_key].ndim == 2:
            w = tensors[w_key]
            out_d, in_d = int(w.shape[0]), int(w.shape[1])
            if in_d == 2 * out_d:
                b_key = f"{adapter_prefix}.bias"
                has_bias = b_key in tensors
                input_adapter = nn.Linear(in_d, out_d, bias=has_bias)
                with torch.no_grad():
                    input_adapter.weight.copy_(w)
                    if has_bias:
                        input_adapter.bias.copy_(tensors[b_key])
                break

    # Group damp-gate tensors by integer index
    grouped: dict[int, dict[str, torch.Tensor]] = {}
    for key, val in tensors.items():
        # Match patterns like:
        #   damp_gate_1.norm.weight, damp_gate_1.proj.weight, damp_gate_1.linear.weight
        #   damp_gates.0.norm.weight, damp_gate.0.proj.weight, gates.0.proj.weight, loop_gates.0.*
        parts = key.split(".")
        idx: int | None = None
        rest: str = ""
        head = parts[0]
        for stem in ("damp_gate_", "loop_gate_", "gate_"):
            if head.startswith(stem) and head[len(stem) :].isdigit():
                idx = int(head[len(stem) :])
                rest = ".".join(parts[1:])
                break
        if idx is None and len(parts) >= 2 and parts[0] in (
            "damp_gate",
            "damp_gates",
            "loop_gate",
            "loop_gates",
            "gates",
            "gate",
        ) and parts[1].isdigit():
            idx = int(parts[1])
            rest = ".".join(parts[2:])
        if idx is not None and rest:
            grouped.setdefault(idx, {})[rest] = val

    def _first_tensor(
        mapping: dict[str, torch.Tensor], *candidates: str
    ) -> torch.Tensor | None:
        for name in candidates:
            t = mapping.get(name)
            if t is not None:
                return t
        return None

    gates: dict[int, TorchDampGate] = {}
    if grouped:
        # Normalize 1-indexed keys (e.g. damp_gate_1, damp_gate_2) to 0-indexed pass_idx
        shift = 1 if (0 not in grouped and 1 in grouped) else 0
        for raw_idx, sub in sorted(grouped.items()):
            pass_idx = raw_idx - shift
            if pass_idx < 0:
                continue
            proj_w = _first_tensor(
                sub, "proj.weight", "linear.weight", "fc.weight", "weight"
            )
            if proj_w is None:
                continue
            proj_b = _first_tensor(
                sub, "proj.bias", "linear.bias", "fc.bias", "bias"
            )
            norm_w = _first_tensor(sub, "norm.weight", "rms_norm.weight")
            d_in = int(proj_w.shape[1]) if proj_w.ndim == 2 else hidden_size
            d_out = int(proj_w.shape[0]) if proj_w.ndim == 2 else 1
            gate = TorchDampGate(
                hidden_size=d_in,
                out_features=d_out,
                bias=(proj_b is not None),
                eps=rms_norm_eps,
            )
            with torch.no_grad():
                gate.proj.weight.copy_(proj_w.view(d_out, d_in))
                if proj_b is not None and gate.proj.bias is not None:
                    gate.proj.bias.copy_(proj_b.view(d_out))
                if norm_w is not None:
                    gate.norm.weight.copy_(norm_w.view(d_in))
            gates[pass_idx] = gate

    bundle = LoopGateBundle(
        gates=gates, input_adapter=input_adapter, source_path=path
    )
    bundle.to(device=device, dtype=dtype)
    bundle.eval()
    return bundle


# ── Linear-attention layer snapshot / dual-plane support ─────────────────────


@dataclass
class LinearLayerSnapshot:
    """Saved pre-step state of a ``LinearAttentionLayer`` for ``layer``-mode sub-steps."""

    conv_states: dict[int, torch.Tensor]
    recurrent_states: dict[int, torch.Tensor]
    has_previous_state: dict[int, bool]
    is_conv_initialized: dict[int, bool]
    is_recurrent_initialized: dict[int, bool]
    conv_kernel_size: dict[int, int]
    dtype: torch.dtype | None
    device: torch.device | None


def snapshot_linear_layer(cache: Any, layer_idx: int) -> LinearLayerSnapshot | None:
    """Capture ``conv_states`` and ``recurrent_states`` before trial sub-steps."""
    layers = getattr(cache, "layers", None)
    if not layers or layer_idx >= len(layers):
        return None
    layer = layers[layer_idx]
    if not isinstance(layer, LinearAttentionCacheLayerMixin):
        return None
    return LinearLayerSnapshot(
        conv_states={
            k: v.clone() for k, v in layer.conv_states.items() if isinstance(v, torch.Tensor)
        },
        recurrent_states={
            k: v.clone()
            for k, v in layer.recurrent_states.items()
            if isinstance(v, torch.Tensor)
        },
        has_previous_state=dict(layer.has_previous_state),
        is_conv_initialized=dict(layer.is_conv_states_initialized),
        is_recurrent_initialized=dict(layer.is_recurrent_states_initialized),
        conv_kernel_size=dict(layer.conv_kernel_size),
        dtype=getattr(layer, "dtype", None),
        device=getattr(layer, "device", None),
    )


def restore_linear_layer(
    cache: Any, layer_idx: int, snapshot: LinearLayerSnapshot | None
) -> None:
    """Restore a ``LinearAttentionLayer`` to ``snapshot`` in place."""
    if snapshot is None:
        return
    layer = cache.layers[layer_idx]
    for k, was_init in snapshot.is_conv_initialized.items():
        layer.is_conv_states_initialized[k] = was_init
        if was_init and k in snapshot.conv_states:
            saved = snapshot.conv_states[k]
            cur = layer.conv_states.get(k)
            if isinstance(cur, torch.Tensor) and cur.shape == saved.shape:
                cur.copy_(saved)
            else:
                layer.conv_states[k] = saved.clone()
        else:
            layer.conv_states[k] = None
    for k, was_init in snapshot.is_recurrent_initialized.items():
        layer.is_recurrent_states_initialized[k] = was_init
        if was_init and k in snapshot.recurrent_states:
            saved = snapshot.recurrent_states[k]
            cur = layer.recurrent_states.get(k)
            if isinstance(cur, torch.Tensor) and cur.shape == saved.shape:
                cur.copy_(saved)
            else:
                layer.recurrent_states[k] = saved.clone()
        else:
            layer.recurrent_states[k] = None
    for k, val in snapshot.has_previous_state.items():
        layer.has_previous_state[k] = val
    for k, val in snapshot.conv_kernel_size.items():
        layer.conv_kernel_size[k] = val
    layer.dtype = snapshot.dtype
    layer.device = snapshot.device


class LoopLinearAttentionLayer(LinearAttentionLayer):
    """Multi-pass ``LinearAttentionLayer`` maintaining an independent recurrent/conv
    plane per loop pass in ``block`` / ``native`` mode.

    HF's ``Qwen3_5GatedDeltaNet.forward`` hardcodes ``state_idx=0`` and reads
    ``layer.conv_states[0]`` / ``layer.recurrent_states[0]`` directly. Swapping
    per-pass plane dicts onto those attributes inside ``set_pass(pass_idx)``
    keeps every pass isolated with zero HF monkey-patching.
    """

    def __init__(self, passes: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._num_passes = max(1, int(passes))
        self._active_pass = 0
        self._planes: list[dict[str, Any]] = []
        # Plane 0 uses the base class's initial dicts; planes 1..R-1 get fresh copies.
        self._planes.append(
            {
                "conv_states": self.conv_states,
                "recurrent_states": self.recurrent_states,
                "has_previous_state": self.has_previous_state,
                "is_conv_states_initialized": self.is_conv_states_initialized,
                "is_recurrent_states_initialized": self.is_recurrent_states_initialized,
                "conv_kernel_size": self.conv_kernel_size,
            }
        )
        keys = list(self.has_previous_state.keys()) or [0]
        for _ in range(1, self._num_passes):
            self._planes.append(
                {
                    "conv_states": {k: None for k in keys},
                    "recurrent_states": {k: None for k in keys},
                    "has_previous_state": {k: False for k in keys},
                    "is_conv_states_initialized": {k: False for k in keys},
                    "is_recurrent_states_initialized": {k: False for k in keys},
                    "conv_kernel_size": {k: None for k in keys},
                }
            )

    def set_pass(self, pass_idx: int) -> None:
        idx = min(max(0, int(pass_idx)), self._num_passes - 1)
        if idx == self._active_pass:
            return
        self._active_pass = idx
        plane = self._planes[idx]
        self.conv_states = plane["conv_states"]
        self.recurrent_states = plane["recurrent_states"]
        self.has_previous_state = plane["has_previous_state"]
        self.is_conv_states_initialized = plane["is_conv_states_initialized"]
        self.is_recurrent_states_initialized = plane["is_recurrent_states_initialized"]
        self.conv_kernel_size = plane["conv_kernel_size"]

    def get_plane_states(
        self, pass_idx: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        idx = min(max(0, int(pass_idx)), self._num_passes - 1)
        plane = self._planes[idx]
        return plane["conv_states"].get(0), plane["recurrent_states"].get(0)

    def reset(self) -> None:
        for p in range(self._num_passes):
            self.set_pass(p)
            super().reset()
        self.set_pass(0)


# ── LoopTwoBankLayer & LoopTwoBankCache ──────────────────────────────────────


class LoopTwoBankLayer(DynamicLayer):
    """Per-layer KV storage for a looped full/sliding/indexed attention layer."""

    is_sliding = False
    is_croppable = True

    def __init__(
        self,
        layer_idx: int,
        cache_ref: LoopTwoBankCache,
        *,
        base_sliding_window: int | None = None,
        kv_manager: KVCacheManager | None = None,
    ) -> None:
        super().__init__()
        self._layer_idx = layer_idx
        self._cache_ref = cache_ref
        self._base_sliding_window = base_sliding_window
        self._kv_manager = kv_manager
        self._cold = False
        self._cold_seq_len = 0

        # Global position tracking for Bank 1
        self.pos_bank1: torch.Tensor = torch.empty(0, dtype=torch.long)
        self._seq_pos_cursor: int = 0
        self._last_pass0_positions: torch.Tensor | None = None

        # Bank 2 (Pass >= 1 SWA planes with W + 32 rollback headroom)
        self._bank2_planes: dict[int, dict[str, torch.Tensor]] = {}
        self._last_active_pos_bank2: dict[int, torch.Tensor] = {}

        # Full per-pass planes when kv_mode == "full"
        self._full_planes: dict[int, dict[str, torch.Tensor]] = {}

        # Optional DSA indexer key cache (DynamicIndexedLayer compatibility)
        self.indexer_keys: torch.Tensor | None = None
        self.is_indexer_initialized: bool = False

    # ── Convenience properties for Bank 2 (Pass 1 -> index 1) ────────────

    @property
    def bank2_keys(self) -> torch.Tensor:
        plane = self._bank2_planes.get(1)
        if plane is not None:
            return plane["keys"]
        return torch.empty(0)

    @property
    def bank2_values(self) -> torch.Tensor:
        plane = self._bank2_planes.get(1)
        if plane is not None:
            return plane["values"]
        return torch.empty(0)

    @property
    def pos_bank2(self) -> torch.Tensor:
        plane = self._bank2_planes.get(1)
        if plane is not None:
            return plane["pos"]
        return torch.empty(0, dtype=torch.long)

    # ── Cold compression support (Bank 1 only, after final pass) ─────────

    def compress(self) -> None:
        if self._kv_manager is None or self._cold or not self.is_initialized:
            return
        if self.keys is None or self.keys.numel() == 0:
            return
        seq_len = int(self.keys.shape[-2])
        w = self._kv_manager.kv_window
        self._cold_seq_len = min(seq_len, w) if w > 0 else seq_len
        self._kv_manager.set(self._layer_idx, (self.keys, self.values))
        self._kv_manager.maybe_evict(self._layer_idx)
        if w > 0 and self.pos_bank1.numel() > w:
            self.pos_bank1 = self.pos_bank1[-w:]
        # Derive dtype/device from the stored tensors: newer transformers
        # releases no longer expose them as layer attributes.
        dtype, device = self.keys.dtype, self.keys.device
        self.keys = torch.tensor([], dtype=dtype, device=device)
        self.values = torch.tensor([], dtype=dtype, device=device)
        self._cold = True

    def decompress(self) -> None:
        if not self._cold or self._kv_manager is None:
            return
        restored = self._kv_manager.get(self._layer_idx, self.keys.device)
        if restored is not None:
            self.keys, self.values = restored
        self._cold = False

    # ── DSA Indexer key cache methods ────────────────────────────────────

    def lazy_initialization_indexer(self, indexer_key_states: torch.Tensor) -> None:
        self.indexer_dtype = indexer_key_states.dtype
        self.indexer_device = indexer_key_states.device
        self.indexer_keys = torch.tensor(
            [], dtype=self.indexer_dtype, device=self.indexer_device
        )
        self.is_indexer_initialized = True

    def update_indexer(self, indexer_key_states: torch.Tensor) -> torch.Tensor:
        if self._cache_ref.trial_only:
            if (
                not self.is_indexer_initialized
                or self.indexer_keys is None
                or self.indexer_keys.numel() == 0
            ):
                return indexer_key_states
            return torch.cat([self.indexer_keys, indexer_key_states], dim=1)
        if self._cache_ref.current_pass >= 1:
            # Pass 2 reuses Pass-1 sparse indices; never pollute Bank-1 indexer_keys.
            if self.is_indexer_initialized and self.indexer_keys is not None:
                return self.indexer_keys
            return indexer_key_states
        if not self.is_indexer_initialized:
            self.lazy_initialization_indexer(indexer_key_states)
        assert self.indexer_keys is not None
        self.indexer_keys = torch.cat([self.indexer_keys, indexer_key_states], dim=1)
        return self.indexer_keys

    # ── Position resolution ──────────────────────────────────────────────

    def _resolve_new_positions(
        self, seq_len: int, pass_idx: int, device: torch.device
    ) -> torch.Tensor:
        explicit = self._cache_ref.step_positions
        if explicit is not None and int(explicit.shape[-1]) == seq_len:
            pos_1d = explicit[0] if explicit.ndim >= 2 else explicit
            return pos_1d.to(device=device, dtype=torch.long)
        if pass_idx >= 1 and self._last_pass0_positions is not None:
            if int(self._last_pass0_positions.numel()) == seq_len:
                return self._last_pass0_positions.to(device=device, dtype=torch.long)
        start = self._seq_pos_cursor
        return torch.arange(start, start + seq_len, device=device, dtype=torch.long)

    # ── Core KV update ───────────────────────────────────────────────────

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del args, kwargs
        if self._cold:
            self.decompress()

        spec = self._cache_ref.loop_spec
        kv_mode = spec.kv_mode
        pass_idx = self._cache_ref.current_pass
        trial = self._cache_ref.trial_only
        seq_len = int(key_states.shape[-2])
        device = key_states.device

        # 1. Trial sub-steps (layer-mode 0..R-2): stash-last without mutating cache!
        if trial:
            if not self.is_initialized or self.keys.numel() == 0:
                return key_states, value_states
            return (
                torch.cat([self.keys, key_states], dim=-2),
                torch.cat([self.values, value_states], dim=-2),
            )

        new_pos = self._resolve_new_positions(seq_len, pass_idx, device)

        # 2. Pass 1 (pass_idx == 0): commit into Bank 1 across all modes.
        if pass_idx == 0:
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
                self.pos_bank1 = torch.empty(0, dtype=torch.long, device=device)
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)
            self.pos_bank1 = torch.cat([self.pos_bank1.to(device), new_pos], dim=0)
            if self._base_sliding_window is not None and self._base_sliding_window > 0:
                cap = self._base_sliding_window
                if int(self.keys.shape[-2]) > cap:
                    self.keys = self.keys[..., -cap:, :]
                    self.values = self.values[..., -cap:, :]
                    self.pos_bank1 = self.pos_bank1[-cap:]
            self._last_pass0_positions = new_pos
            if seq_len > 0:
                self._seq_pos_cursor = int(new_pos[-1].item()) + 1
            return self.keys, self.values

        # 3. Pass >= 1 in "shared" mode: read Bank 1 directly (0 B extra KV).
        if kv_mode == "shared":
            return self.keys, self.values

        # 4. Pass >= 1 in "full" mode: independent full KV plane per pass.
        if kv_mode == "full":
            plane = self._full_planes.get(pass_idx)
            if plane is None:
                plane = {
                    "keys": torch.tensor([], dtype=key_states.dtype, device=device),
                    "values": torch.tensor([], dtype=value_states.dtype, device=device),
                    "pos": torch.empty(0, dtype=torch.long, device=device),
                }
                self._full_planes[pass_idx] = plane
            plane["keys"] = torch.cat([plane["keys"], key_states], dim=-2)
            plane["values"] = torch.cat([plane["values"], value_states], dim=-2)
            plane["pos"] = torch.cat([plane["pos"].to(device), new_pos], dim=0)
            return plane["keys"], plane["values"]

        # 5. Two-Bank Hybrid modes ("hybrid-disjoint", "hybrid-overlap", "hybrid-overlap-debias"):
        #    Bank 1 is strictly READ-ONLY; Bank 2 keeps W + 32 slots and exposes active window.
        swa_w = max(1, int(spec.swa_window))
        max_keep = swa_w + _BANK2_ROLLBACK_HEADROOM
        plane2 = self._bank2_planes.get(pass_idx)
        if plane2 is None:
            plane2 = {
                "keys": torch.tensor([], dtype=key_states.dtype, device=device),
                "values": torch.tensor([], dtype=value_states.dtype, device=device),
                "pos": torch.empty(0, dtype=torch.long, device=device),
            }
            self._bank2_planes[pass_idx] = plane2

        b2_k = torch.cat([plane2["keys"], key_states], dim=-2)
        b2_v = torch.cat([plane2["values"], value_states], dim=-2)
        b2_pos = torch.cat([plane2["pos"].to(device), new_pos], dim=0)
        if int(b2_k.shape[-2]) > max_keep:
            b2_k = b2_k[..., -max_keep:, :]
            b2_v = b2_v[..., -max_keep:, :]
            b2_pos = b2_pos[-max_keep:]
        plane2["keys"] = b2_k
        plane2["values"] = b2_v
        plane2["pos"] = b2_pos

        min_q = int(new_pos.min().item()) if seq_len > 0 else 0
        min_active_pos = min_q - swa_w + 1
        active_keep = b2_pos >= min_active_pos
        k2_active = b2_k[:, :, active_keep, :]
        v2_active = b2_v[:, :, active_keep, :]
        self._last_active_pos_bank2[pass_idx] = b2_pos[active_keep]

        k_cat = torch.cat([self.keys, k2_active], dim=-2)
        v_cat = torch.cat([self.values, v2_active], dim=-2)
        return k_cat, v_cat

    def projected_active_pos_bank2(
        self, pass_idx: int, q_pos_1d: torch.Tensor
    ) -> torch.Tensor:
        """Return the exact ``pos_bank2`` slice matching ``K_bank2_active`` for ``q_pos_1d``,
        whether called BEFORE or AFTER ``update()`` in Pass >= 1."""
        swa_w = max(1, int(self._cache_ref.loop_spec.swa_window))
        max_keep = swa_w + _BANK2_ROLLBACK_HEADROOM
        device = q_pos_1d.device
        seq_len = int(q_pos_1d.numel())
        plane2 = self._bank2_planes.get(pass_idx)
        cur_pos = (
            plane2["pos"].to(device)
            if plane2 is not None and plane2["pos"].numel() > 0
            else torch.empty(0, dtype=torch.long, device=device)
        )
        # Check if update() already appended q_pos_1d on this step
        already_updated = (
            seq_len > 0
            and int(cur_pos.numel()) >= seq_len
            and bool(torch.equal(cur_pos[-seq_len:], q_pos_1d))
        )
        full_pos = cur_pos if already_updated else torch.cat([cur_pos, q_pos_1d], dim=0)
        if int(full_pos.numel()) > max_keep:
            full_pos = full_pos[-max_keep:]
        min_q = int(q_pos_1d.min().item()) if seq_len > 0 else 0
        min_active_pos = min_q - swa_w + 1
        return full_pos[full_pos >= min_active_pos]

    def projected_full_plane_pos(
        self, pass_idx: int, q_pos_1d: torch.Tensor
    ) -> torch.Tensor:
        device = q_pos_1d.device
        seq_len = int(q_pos_1d.numel())
        plane = self._full_planes.get(pass_idx)
        cur_pos = (
            plane["pos"].to(device)
            if plane is not None and plane["pos"].numel() > 0
            else torch.empty(0, dtype=torch.long, device=device)
        )
        already_updated = (
            seq_len > 0
            and int(cur_pos.numel()) >= seq_len
            and bool(torch.equal(cur_pos[-seq_len:], q_pos_1d))
        )
        return cur_pos if already_updated else torch.cat([cur_pos, q_pos_1d], dim=0)

    def get_seq_length(self) -> int:
        if self._cold:
            return self._cold_seq_len
        return super().get_seq_length()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def crop(self, tokens_to_remove: int) -> None:
        if self._cold:
            self.decompress()
        cur_len = self.get_seq_length()
        if tokens_to_remove == 0 or cur_len == 0:
            return
        if tokens_to_remove > 0:
            # Legacy HF convention: positive integer = target keep_len
            if tokens_to_remove >= cur_len:
                return
            remove_count = cur_len - tokens_to_remove
        else:
            remove_count = min(cur_len, -tokens_to_remove)
        if remove_count <= 0:
            return

        # Crop Bank 1
        if remove_count >= cur_len:
            self.keys = self.keys[..., :0, :]
            self.values = self.values[..., :0, :]
            self.pos_bank1 = self.pos_bank1[:0]
        else:
            self.keys = self.keys[..., :-remove_count, :]
            self.values = self.values[..., :-remove_count, :]
            self.pos_bank1 = self.pos_bank1[:-remove_count]

        # Crop DSA indexer keys if present
        if (
            self.is_indexer_initialized
            and self.indexer_keys is not None
            and self.indexer_keys.numel() > 0
        ):
            idx_len = int(self.indexer_keys.shape[1])
            if remove_count >= idx_len:
                self.indexer_keys = self.indexer_keys[:, :0, :]
            else:
                self.indexer_keys = self.indexer_keys[:, :-remove_count, :]

        # Crop Bank 2 SWA planes (preserving older retained window entries!)
        for pass_idx, plane2 in self._bank2_planes.items():
            b2_len = int(plane2["keys"].shape[-2])
            if b2_len <= 0:
                continue
            if remove_count >= b2_len:
                plane2["keys"] = plane2["keys"][..., :0, :]
                plane2["values"] = plane2["values"][..., :0, :]
                plane2["pos"] = plane2["pos"][:0]
            else:
                plane2["keys"] = plane2["keys"][..., :-remove_count, :]
                plane2["values"] = plane2["values"][..., :-remove_count, :]
                plane2["pos"] = plane2["pos"][:-remove_count]
            self._last_active_pos_bank2.pop(pass_idx, None)

        # Crop full planes if kv_mode == "full"
        for plane in self._full_planes.values():
            f_len = int(plane["keys"].shape[-2])
            if f_len <= 0:
                continue
            if remove_count >= f_len:
                plane["keys"] = plane["keys"][..., :0, :]
                plane["values"] = plane["values"][..., :0, :]
                plane["pos"] = plane["pos"][:0]
            else:
                plane["keys"] = plane["keys"][..., :-remove_count, :]
                plane["values"] = plane["values"][..., :-remove_count, :]
                plane["pos"] = plane["pos"][:-remove_count]

        self._seq_pos_cursor = (
            int(self.pos_bank1[-1].item()) + 1 if self.pos_bank1.numel() > 0 else 0
        )
        self._last_pass0_positions = None

    def reset(self) -> None:
        super().reset()
        self.pos_bank1 = torch.empty(0, dtype=torch.long)
        self._seq_pos_cursor = 0
        self._last_pass0_positions = None
        self._bank2_planes.clear()
        self._last_active_pos_bank2.clear()
        self._full_planes.clear()
        if self.is_indexer_initialized and self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys[:, :0, :]


def _needs_structured_config_cache(config: Any) -> bool:
    if config is None:
        return False
    tcfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    layer_types = getattr(tcfg, "layer_types", None) or ()
    if any(
        lt in layer_types
        for lt in (
            "linear_attention",
            "sliding_attention",
            "chunked_attention",
            "deepseek_sparse_attention",
            "qwen_sparse_attention",
            "hybrid",
            "hybrid_sliding",
        )
    ):
        return True
    if getattr(tcfg, "sliding_window", None) is not None:
        return True
    if hasattr(tcfg, "index_topk"):
        return True
    return False


class LoopTwoBankCache(DynamicCache):
    """HF ``DynamicCache`` subclass supporting Layer/Block/Native Loop Transformers.

    Note: ``type(cache) is DynamicCache`` is intentionally ``False`` so
    ``SWLPRunner``'s uniform-layer ``PrefixKVCache`` safely skips it, while
    ``isinstance(cache, Cache)`` and ``isinstance(cache, DynamicCache)`` are ``True``.
    """

    def __init__(
        self,
        loop_spec: LoopSpec,
        config: Any = None,
        num_layers: int = 0,
        kv_manager: KVCacheManager | None = None,
    ) -> None:
        if _needs_structured_config_cache(config):
            super().__init__(config=config)
        else:
            super().__init__()
            total = num_layers
            if total <= 0 and config is not None:
                tcfg = config.get_text_config() if hasattr(config, "get_text_config") else config
                total = int(
                    getattr(tcfg, "num_hidden_layers", 0)
                    or getattr(tcfg, "n_layer", 0)
                    or 0
                )
            if total > 0:
                self.layers = [DynamicLayer() for _ in range(total)]
                self.layer_class_to_replicate = None

        self.loop_spec = loop_spec
        self._kv_manager = kv_manager
        self.current_pass: int = 0
        self.trial_only: bool = False
        self.step_positions: torch.Tensor | None = None

        # Upgrade layers into loop-aware variants (and optional cold-compression on non-looped)
        for idx in range(len(self.layers)):
            base_layer = self.layers[idx]
            if self.is_looped_layer(idx):
                if isinstance(base_layer, LinearAttentionCacheLayerMixin):
                    if loop_spec.mode in ("block", "native"):
                        self.layers[idx] = LoopLinearAttentionLayer(
                            passes=loop_spec.passes
                        )
                else:
                    base_sw = (
                        getattr(base_layer, "sliding_window", None)
                        if isinstance(base_layer, DynamicSlidingWindowLayer)
                        else None
                    )
                    new_layer = LoopTwoBankLayer(
                        idx,
                        self,
                        base_sliding_window=base_sw,
                        kv_manager=kv_manager,
                    )
                    if isinstance(base_layer, DynamicIndexedLayer):
                        new_layer.indexer_keys = base_layer.indexer_keys
                        new_layer.is_indexer_initialized = base_layer.is_indexer_initialized
                    self.layers[idx] = new_layer
            elif kv_manager is not None and type(base_layer) is DynamicLayer:
                from .compressed_cache import CompressedDynamicLayer

                self.layers[idx] = CompressedDynamicLayer(idx, kv_manager)

    # ── State transitions ────────────────────────────────────────────────

    def is_looped_layer(self, layer_idx: int) -> bool:
        return (
            self.loop_spec.enabled
            and self.loop_spec.start <= layer_idx <= self.loop_spec.end
        )

    def is_looped_attention_layer(self, layer_idx: int) -> bool:
        return (
            self.is_looped_layer(layer_idx)
            and layer_idx < len(self.layers)
            and isinstance(self.layers[layer_idx], LoopTwoBankLayer)
        )

    def uses_two_bank(self, layer_idx: int) -> bool:
        return self.is_looped_attention_layer(layer_idx) and (
            self.loop_spec.kv_mode
            in ("hybrid-disjoint", "hybrid-overlap", "hybrid-overlap-debias")
        )

    def set_loop_pass(self, pass_idx: int) -> None:
        self.current_pass = max(0, int(pass_idx))
        for idx in range(
            max(0, self.loop_spec.start),
            min(len(self.layers), self.loop_spec.end + 1),
        ):
            layer = self.layers[idx]
            if isinstance(layer, LoopLinearAttentionLayer):
                layer.set_pass(self.current_pass)

    def set_trial_only(self, trial: bool) -> None:
        self.trial_only = bool(trial)

    def set_step_positions(self, position_ids: torch.Tensor | None) -> None:
        self.step_positions = position_ids

    def _ensure_layer_slot(self, layer_idx: int) -> None:
        while len(self.layers) <= layer_idx:
            idx = len(self.layers)
            if self.is_looped_layer(idx):
                self.layers.append(
                    LoopTwoBankLayer(idx, self, kv_manager=self._kv_manager)
                )
            else:
                self.layers.append(DynamicLayer())

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_layer_slot(layer_idx)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    # ── Exact Pass-2 Two-Bank / Multi-Pass Attention Mask ────────────────

    def build_pass2_attention_mask(
        self,
        layer_idx: int,
        query_positions: torch.Tensor | None,
        dtype: torch.dtype,
        device: torch.device,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build exact 4D float additive mask ``[B, 1, S_q, M_total]`` for Pass >= 1.

        Enforces:
        - Causality ``pos <= q_pos`` on both Bank 1 and Bank 2 (zero future leakage
          during multi-token prefill and speculative draft sweeps!).
        - Bank-2 SWA window ``pos_bank2 >= q_pos - W + 1``.
        - ``hybrid-disjoint``: masks Bank-1 positions inside Bank-2's active window
          (exact ``t + 1`` partition with zero softmax dilution & zero BOS-sink jump).
        - ``hybrid-overlap-debias``: adds ``-ln(2)`` to both Bank-1 and Bank-2 entries
          for positions present in both banks inside ``[q_pos - W + 1 .. q_pos]``.
        - ``hybrid-overlap``: ``0.0`` on all causally/window valid entries in both banks.
        """
        self._ensure_layer_slot(layer_idx)
        layer = self.layers[layer_idx]
        assert isinstance(layer, LoopTwoBankLayer)
        if layer._cold:
            layer.decompress()

        if query_positions is None:
            if layer._last_pass0_positions is not None:
                q_pos_2d = layer._last_pass0_positions.unsqueeze(0).to(
                    device=device, dtype=torch.long
                )
            else:
                cur = max(0, layer._seq_pos_cursor - 1)
                q_pos_2d = torch.tensor([[cur]], device=device, dtype=torch.long)
        elif query_positions.ndim == 1:
            q_pos_2d = query_positions.unsqueeze(0).to(device=device, dtype=torch.long)
        else:
            q_pos_2d = query_positions.to(device=device, dtype=torch.long)

        batch_size, s_q = int(q_pos_2d.shape[0]), int(q_pos_2d.shape[1])
        q_pos = q_pos_2d.unsqueeze(-1)  # [B, S_q, 1]
        q_pos_1d = q_pos_2d[0]
        min_val = torch.finfo(dtype).min
        kv_mode = self.loop_spec.kv_mode
        pass_idx = max(1, self.current_pass)

        # Single-plane modes ("shared" or "full")
        if kv_mode in ("shared", "full"):
            p = (
                layer.pos_bank1.to(device=device)
                if kv_mode == "shared"
                else layer.projected_full_plane_pos(pass_idx, q_pos_1d)
            )
            p_row = p.view(1, 1, -1)  # [1, 1, M]
            valid = p_row <= q_pos
            if padding_mask is not None and int(padding_mask.shape[-1]) >= int(p.numel()):
                pad_ok = padding_mask[:, : int(p.numel())].bool().unsqueeze(1)
                valid = valid & pad_ok
            mask = torch.where(
                valid,
                torch.zeros(1, dtype=dtype, device=device),
                torch.full((1,), min_val, dtype=dtype, device=device),
            )
            return mask.unsqueeze(1)  # [B, 1, S_q, M]

        # Two-Bank modes ("hybrid-disjoint", "hybrid-overlap", "hybrid-overlap-debias")
        swa_w = max(1, int(self.loop_spec.swa_window))
        p1 = layer.pos_bank1.to(device=device)  # [M1]
        p2 = layer.projected_active_pos_bank2(pass_idx, q_pos_1d)  # [M2]
        m1 = int(p1.numel())
        m2 = int(p2.numel())

        p1_row = p1.view(1, 1, m1)  # [1, 1, M1]
        p2_row = p2.view(1, 1, m2)  # [1, 1, M2]

        valid1 = p1_row <= q_pos  # [B, S_q, M1]
        valid2 = (p2_row <= q_pos) & (p2_row >= (q_pos - swa_w + 1))  # [B, S_q, M2]

        if padding_mask is not None:
            pad_len = int(padding_mask.shape[-1])
            if m1 > 0 and pad_len >= m1:
                valid1 = valid1 & padding_mask[:, :m1].bool().unsqueeze(1)
            if m2 > 0:
                p2_clamped = p2.clamp(min=0, max=max(0, pad_len - 1))
                pad2 = padding_mask.index_select(1, p2_clamped).bool().unsqueeze(1)
                valid2 = valid2 & pad2

        zero_t = torch.zeros(1, dtype=dtype, device=device)
        min_t = torch.full((1,), min_val, dtype=dtype, device=device)

        if kv_mode == "hybrid-disjoint":
            if m2 > 0:
                p2_min = p2.min()
                win_start = torch.clamp(q_pos - swa_w + 1, min=int(p2_min.item()))
                valid1 = valid1 & (p1_row < win_start)
            mask1 = torch.where(valid1, zero_t, min_t)
            mask2 = torch.where(valid2, zero_t, min_t)
        elif kv_mode == "hybrid-overlap-debias":
            neg_ln2 = torch.full((1,), -math.log(2.0), dtype=dtype, device=device)
            if m1 > 0 and m2 > 0:
                eq = p1.unsqueeze(1) == p2.unsqueeze(0)  # [M1, M2]
                in_p2_for_p1 = eq.any(dim=1).view(1, 1, m1)
                in_p1_for_p2 = eq.any(dim=0).view(1, 1, m2)
                overlap1 = valid1 & (p1_row >= (q_pos - swa_w + 1)) & in_p2_for_p1
                overlap2 = valid2 & in_p1_for_p2
            else:
                overlap1 = torch.zeros((batch_size, s_q, m1), dtype=torch.bool, device=device)
                overlap2 = torch.zeros((batch_size, s_q, m2), dtype=torch.bool, device=device)
            mask1 = torch.where(overlap1, neg_ln2, torch.where(valid1, zero_t, min_t))
            mask2 = torch.where(overlap2, neg_ln2, torch.where(valid2, zero_t, min_t))
        else:  # "hybrid-overlap"
            mask1 = torch.where(valid1, zero_t, min_t)
            mask2 = torch.where(valid2, zero_t, min_t)

        return torch.cat([mask1, mask2], dim=-1).unsqueeze(1)  # [B, 1, S_q, M1 + M2]

    def augment_topk_for_pass2(
        self,
        layer_idx: int,
        pass1_topk: torch.Tensor,
        query_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        """Append Bank-2 column indices ``[M1 .. M1 + M2 - 1]`` to Pass-1's ``topk_indices``
        so ``GlmMoeDsaAttention`` unmasks both Pass-1 sparse top-k AND Bank-2 SWA in one softmax."""
        if not self.uses_two_bank(layer_idx):
            return pass1_topk
        layer = self.layers[layer_idx]
        assert isinstance(layer, LoopTwoBankLayer)
        device = pass1_topk.device
        if query_positions is not None:
            q_1d = (
                query_positions[0] if query_positions.ndim >= 2 else query_positions
            ).to(device=device, dtype=torch.long)
        elif layer._last_pass0_positions is not None:
            q_1d = layer._last_pass0_positions.to(device=device, dtype=torch.long)
        else:
            cur_idx = max(0, layer._seq_pos_cursor - 1)
            q_1d = torch.tensor([cur_idx], device=device, dtype=torch.long)
        m1 = int(layer.pos_bank1.numel())
        p2 = layer.projected_active_pos_bank2(max(1, self.current_pass), q_1d)
        m2 = int(p2.numel())
        if m2 <= 0:
            return pass1_topk
        b2_cols = torch.arange(m1, m1 + m2, device=device, dtype=pass1_topk.dtype)
        b2_cols = b2_cols.view(1, 1, m2).expand(
            pass1_topk.shape[0], pass1_topk.shape[1], m2
        )
        return torch.cat([pass1_topk, b2_cols], dim=-1)

    # ── Cropping & compression ───────────────────────────────────────────

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove == 0:
            return
        for layer in self.layers:
            if isinstance(layer, LinearAttentionCacheLayerMixin):
                continue
            if tokens_to_remove > 0:
                cur = layer.get_seq_length()
                if cur > tokens_to_remove:
                    layer.crop(-(cur - tokens_to_remove))
            else:
                layer.crop(tokens_to_remove)

    def compress_layer(self, layer_idx: int) -> None:
        if 0 <= layer_idx < len(self.layers):
            layer = self.layers[layer_idx]
            if hasattr(layer, "compress"):
                layer.compress()


# ── MoE routing pin for zero-extra-pread layer-mode sub-stepping ─────────────


class _MoeRoutingPinHandle:
    def __init__(self, expert_sched: Any = None) -> None:
        self._expert_sched = expert_sched
        self.substep: int = 0

    def set_substep(self, substep: int, *, is_trial: bool) -> None:
        self.substep = substep
        if self._expert_sched is not None and hasattr(
            self._expert_sched, "set_routing_frozen"
        ):
            self._expert_sched.set_routing_frozen(is_trial)


@contextmanager
def pin_moe_routing(
    block: nn.Module, expert_sched: Any = None
) -> Iterator[_MoeRoutingPinHandle]:
    """Pin MoE router outputs computed on sub-step 0 across sub-steps ``1..R-1``."""
    handle = _MoeRoutingPinHandle(expert_sched=expert_sched)
    patched: list[tuple[nn.Module, Any]] = []
    for child in block.children():
        gate = getattr(child, "gate", None)
        experts = getattr(child, "experts", None)
        if isinstance(gate, nn.Module) and experts is not None:
            orig_forward = gate.forward
            cache_box: dict[str, Any] = {}

            def _make_pinned(orig: Any, box: dict[str, Any]):
                def _pinned_forward(*args: Any, **kwargs: Any) -> Any:
                    if handle.substep == 0 or "out" not in box:
                        box["out"] = orig(*args, **kwargs)
                    return box["out"]

                return _pinned_forward

            gate.forward = _make_pinned(orig_forward, cache_box)  # type: ignore[method-assign]
            patched.append((gate, orig_forward))
    try:
        yield handle
    finally:
        if expert_sched is not None and hasattr(expert_sched, "set_routing_frozen"):
            expert_sched.set_routing_frozen(False)
        for gate, orig_forward in patched:
            gate.forward = orig_forward  # type: ignore[method-assign]


__all__ = [
    "LOOP_SHARD_FILENAME",
    "LoopGateBundle",
    "LoopLinearAttentionLayer",
    "LoopSpec",
    "LoopTwoBankCache",
    "LoopTwoBankLayer",
    "StepSpec",
    "TorchDampGate",
    "apply_damped_euler_step",
    "detect_native_loop_config",
    "load_torch_loop_gates",
    "parse_layer_set",
    "parse_layer_span",
    "pin_moe_routing",
    "resolve_loop_spec",
    "restore_linear_layer",
    "rk_stage_coeffs",
    "snapshot_linear_layer",
]
