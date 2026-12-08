import math
import os
import time
from dataclasses import dataclass
from typing import Any

import gradio as gr
import torch

from modules import script_callbacks, shared

ANIMA_COEFFICIENTS = (
    16.440769544691957,
    -21.14123745515793,
    13.006701290921894,
    -1.6731977662609427,
    0.08632681059623949,
)

_STEP_INFO_KEY = "anima_teacache_step_info"

PRESETS = {
    "Custom": None,
    "Euler a - Conservative": (1.0, 0.0, 1.0),
    "Euler a - Balanced": (1.5, 0.0, 1.0),
    "Euler a - Aggressive": (2.5, 0.0, 1.0),
    "ER SDE - Conservative": (0.15, 0.0, 1.0),
    "ER SDE - Balanced": (0.2, 0.0, 1.0),
    "ER SDE - Aggressive": (0.35, 0.0, 1.0),
    "Euler - Conservative": (0.05, 0.0, 1.0),
    "Euler - Balanced": (0.075, 0.3, 1.0),
    "Euler - Aggressive": (0.075, 0.1, 1.0),
}

_STATS = {
    "calls": 0,
    "full": 0,
    "cached": 0,
    "full_time": 0.0,
    "cached_time": 0.0,
    "step_info_missing": 0,
    "sigmas_missing": 0,
    "sampling_sigmas_missing": 0,
    "step_info_other": 0,
    "layout_missing": 0,
    "schedule_reset": 0,
    "signature_reset": 0,
    "keys_logged": False,
}


def poly1d(coefficients, value):
    result = 0.0
    for coefficient in coefficients:
        result = result * value + coefficient
    return result


@dataclass
class CacheEntry:
    previous_modulated_input: torch.Tensor | None = None
    previous_residual: torch.Tensor | None = None
    accumulated_distance: float = 0.0
    signature: tuple[Any, ...] | None = None
    last_relative_l1: float = -1.0
    last_scaled: float = -1.0
    last_numel: int = 0


@dataclass
class CacheDecision:
    should_calc: bool
    cacheable: bool
    keys: list[Any]
    slices: list[slice]


class AnimaTeaCacheRuntime:
    def __init__(self, rel_l1_thresh, start_percent, end_percent, cache_device, highres_mult=1.0):
        self.rel_l1_thresh = rel_l1_thresh
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.cache_device = cache_device
        self.highres_mult = highres_mult
        self.thresh_scale = 1.0
        self.entries: dict[Any, CacheEntry] = {}
        self.schedule_key = None
        self.last_step_index = None
        self.on_signature_reset = None

    def reset(self):
        self.entries.clear()
        self.thresh_scale = 1.0
        self.schedule_key = None
        self.last_step_index = None

    def build_step_info(self, transformer_options):
        current_sigmas = transformer_options.get("sigmas")
        sample_sigmas = transformer_options.get("sampling_sigmas")
        if not torch.is_tensor(current_sigmas) or not torch.is_tensor(sample_sigmas):
            return None

        sigmas = sample_sigmas.detach().flatten()
        total_steps = sigmas.numel() - 1
        if total_steps <= 0:
            return None

        current_sigma = current_sigmas.detach().flatten()[0].to(device=sigmas.device, dtype=sigmas.dtype)
        diffs = (sigmas[:-1] - current_sigma).abs()
        step_index = int(diffs.argmin().item())
        closest = sigmas[:-1][step_index]
        if (closest - current_sigma).abs().item() > 1e-3 * max(float(current_sigma.abs().item()), 1e-4):
            # current sigma is not a schedule point (e.g. SPEED patches sigmas with t_tilde at transitions):
            # fall back to monotonic indexing instead of argmin to avoid duplicate/skipped/regressed steps
            if self.last_step_index is not None:
                step_index = min(self.last_step_index + 1, sigmas.numel() - 2)
        percent = step_index / total_steps
        return {
            "index": step_index,
            "total": total_steps,
            "percent": percent,
            "schedule_key": tuple(sigmas.float().cpu().tolist()),
        }

    def split_layout(self, tensor, transformer_options):
        labels = transformer_options.get("cond_or_uncond")
        uuids = transformer_options.get("uuids")
        if not labels:
            return [0], [slice(0, tensor.shape[0])]
        if tensor.shape[0] % len(labels) != 0:
            return None

        chunk_size = tensor.shape[0] // len(labels)
        occurrences = {}
        keys = []
        slices = []
        for index, label in enumerate(labels):
            uuid = uuids[index] if uuids and len(uuids) == len(labels) else None
            identity = (label, uuid)
            occurrence = occurrences.get(identity, 0)
            occurrences[identity] = occurrence + 1
            keys.append((label, uuid, occurrence))
            slices.append(slice(index * chunk_size, (index + 1) * chunk_size))
        return keys, slices

    def decide(self, modulated_input, transformer_options):
        step_info = transformer_options.get(_STEP_INFO_KEY)
        layout = self.split_layout(modulated_input, transformer_options)
        if step_info is None or layout is None:
            self.reset()
            return CacheDecision(True, False, [], [])

        step_index = step_info["index"]
        schedule_key = step_info["schedule_key"]
        if (
            self.schedule_key != schedule_key
            or (step_index == 0 and self.last_step_index != 0)
            or (self.last_step_index is not None and step_index < self.last_step_index)
        ):
            self.reset()
            self.schedule_key = schedule_key
        self.last_step_index = step_index

        keys, slices = layout
        in_range = self.start_percent <= step_info["percent"] <= self.end_percent
        boundary = step_index == 0 or step_index == step_info["total"] - 1
        force_full = not in_range or boundary

        current_inputs = []
        for key, section in zip(keys, slices):
            current = modulated_input[section].detach().to(self.cache_device)
            current_inputs.append(current)
            entry = self.entries.setdefault(key, CacheEntry())
            signature = (tuple(current.shape), current.dtype, tuple(modulated_input[section].stride()))

            if entry.signature != signature:
                numel = int(current.numel())
                if entry.last_numel > 0 and numel > entry.last_numel:
                    # Resolution went up (SPEED and other progressive-resolution
                    # samplers). The modulated input now changes several times
                    # faster per step, so the absolute threshold becomes
                    # unreachable and the cache never hits again. Relax it.
                    self.thresh_scale = max(1.0, float(self.highres_mult))
                elif entry.last_numel > 0 and numel < entry.last_numel:
                    self.thresh_scale = 1.0
                entry.last_numel = numel
                entry.previous_modulated_input = None
                entry.previous_residual = None
                entry.accumulated_distance = 0.0
                entry.signature = signature
                force_full = True
                if self.on_signature_reset is not None:
                    self.on_signature_reset()

            previous = entry.previous_modulated_input
            if previous is None or entry.previous_residual is None:
                force_full = True
            elif not force_full:
                denominator = previous.abs().mean()
                if not torch.isfinite(denominator) or denominator.item() <= 0.0:
                    force_full = True
                else:
                    relative_l1 = ((current - previous).abs().mean() / denominator).float().item()
                    scaled = poly1d(ANIMA_COEFFICIENTS, relative_l1)
                    entry.last_relative_l1 = relative_l1
                    entry.last_scaled = scaled
                    if not math.isfinite(scaled):
                        force_full = True
                    else:
                        entry.accumulated_distance += scaled
                        if entry.accumulated_distance >= self.rel_l1_thresh * self.thresh_scale:
                            force_full = True

        for key, current in zip(keys, current_inputs):
            self.entries[key].previous_modulated_input = current

        if force_full:
            for key in keys:
                self.entries[key].accumulated_distance = 0.0

        return CacheDecision(force_full, True, keys, slices)

    def commit_residual(self, decision, residual):
        if not decision.cacheable:
            return
        for key, section in zip(decision.keys, decision.slices):
            self.entries[key].previous_residual = residual[section].detach().to(self.cache_device)

    def reuse_residual(self, decision, hidden_states):
        residuals = []
        for key in decision.keys:
            residual = self.entries[key].previous_residual
            if residual is None:
                raise RuntimeError("Anima TeaCache residual is not initialized")
            residuals.append(residual.to(device=hidden_states.device, dtype=hidden_states.dtype))
        return hidden_states + torch.cat(residuals, dim=0)

    @staticmethod
    def first_block_modulated_input(diffusion_model, hidden_states, timestep_embedding, adaln_lora, extra_pos_emb):
        block = diffusion_model.blocks[0]
        block_input = hidden_states
        if extra_pos_emb is not None:
            block_input = block_input + extra_pos_emb

        modulation = block.adaln_modulation_self_attn(timestep_embedding)
        modulation = modulation + adaln_lora
        shift, scale, _ = modulation.chunk(3, dim=-1)
        shift = shift[:, :, None, None, :]
        scale = scale[:, :, None, None, :]
        return block.layer_norm_self_attn(block_input) * (1 + scale) + shift


_runtime = None
_original_forward = None
_patched = False


def resolve_params():
    try:
        if not getattr(shared.opts, "anima_teacache_enabled", False):
            return None
        preset = getattr(shared.opts, "anima_teacache_preset", "Custom")
        values = PRESETS.get(preset)
        if values is None:
            rel_l1_thresh = float(getattr(shared.opts, "anima_teacache_rel_l1_thresh", 0.05))
            start_percent = float(getattr(shared.opts, "anima_teacache_start_percent", 0.0))
            end_percent = float(getattr(shared.opts, "anima_teacache_end_percent", 1.0))
        else:
            rel_l1_thresh, start_percent, end_percent = values
        cache_device = getattr(shared.opts, "anima_teacache_cache_device", "cpu")
        highres_mult = float(getattr(shared.opts, "anima_teacache_highres_mult", 1.0))
        return rel_l1_thresh, start_percent, end_percent, torch.device("cuda" if cache_device == "cuda" else "cpu"), highres_mult
    except Exception:
        return None


def debug_enabled():
    return os.environ.get("ANIMA_TEACACHE_DEBUG") == "1" or bool(getattr(shared.opts, "anima_teacache_debug", False))


def print_summary():
    total = _STATS["full"] + _STATS["cached"]
    rate = 100.0 * _STATS["cached"] / total if total else 0.0
    avg_full = _STATS["full_time"] / max(1, _STATS["full"]) * 1000.0
    avg_cached = _STATS["cached_time"] / max(1, _STATS["cached"]) * 1000.0
    entries = len(_runtime.entries) if _runtime is not None else 0
    print(
        "[Anima TeaCache] summary: calls=%d full=%d cached=%d (%.0f%%) | "
        "step_info_missing=%d (sigmas=%d sampling_sigmas=%d other=%d) layout_missing=%d "
        "schedule_reset=%d signature_reset=%d entries=%d | avg full=%.0fms cached=%.0fms" % (
            _STATS["calls"], _STATS["full"], _STATS["cached"], rate,
            _STATS["step_info_missing"], _STATS["sigmas_missing"], _STATS["sampling_sigmas_missing"], _STATS["step_info_other"],
            _STATS["layout_missing"], _STATS["schedule_reset"], _STATS["signature_reset"], entries,
            avg_full, avg_cached,
        )
    )
    # Counters are per-run. Without this the next generation inherits the
    # previous run's totals and the averages grow without bound.
    for key in ("calls", "full", "cached", "full_time", "cached_time", "step_info_missing",
                "sigmas_missing", "sampling_sigmas_missing", "step_info_other",
                "layout_missing", "schedule_reset", "signature_reset"):
        _STATS[key] = 0
    if _runtime is not None:
        _runtime.thresh_scale = 1.0


def install():
    global _runtime, _original_forward, _patched
    if _patched:
        return
    try:
        from backend.nn.anima import Anima
    except Exception as e:
        print(f"[Anima TeaCache] WARNING: failed to import backend.nn.anima, extension inactive: {e}")
        return
    _original_forward = Anima.forward
    Anima.forward = teacache_forward
    _runtime = AnimaTeaCacheRuntime(0.05, 0.0, 1.0, torch.device("cpu"))
    _runtime.on_signature_reset = lambda: _STATS.__setitem__("signature_reset", _STATS["signature_reset"] + 1)
    _patched = True
    print(f"[Anima TeaCache] installed: patched {Anima.__module__}.Anima.forward (was {getattr(_original_forward, '__qualname__', str(_original_forward))})")


def teacache_forward(self, x, timesteps, context, padding_mask=None, **kwargs):
    t0 = time.perf_counter()
    if not _patched:
        install()
    if _original_forward is None:
        raise RuntimeError("Anima TeaCache failed to install")

    params = resolve_params()
    if params is None or params[0] <= 0.0:
        return _original_forward(self, x, timesteps, context, padding_mask=padding_mask, **kwargs)

    debug = debug_enabled()
    rel_l1_thresh, start_percent, end_percent, cache_device, highres_mult = params
    runtime = _runtime
    runtime.rel_l1_thresh = rel_l1_thresh
    runtime.start_percent = start_percent
    runtime.end_percent = end_percent
    runtime.cache_device = cache_device
    runtime.highres_mult = highres_mult

    orig_shape = list(x.shape)

    from backend.args import dynamic_args
    for ref in dynamic_args.ref_latents:
        if x.shape[0] == 2:
            ref = torch.cat((ref, ref), dim=0)
        x = torch.cat((x, ref.to(x)), dim=2)

    from backend.utils import pad_to_patch_size
    x = pad_to_patch_size(x, (self.patch_temporal, self.patch_spatial, self.patch_spatial))

    hidden_states, rope_embedding, extra_pos_emb = self.prepare_embedded_sequence(x, padding_mask=padding_mask)

    if timesteps.ndim == 1:
        timesteps = timesteps.unsqueeze(1)
    timestep_embedding, adaln_lora = self.t_embedder[1](self.t_embedder[0](timesteps).to(hidden_states.dtype))
    timestep_embedding = self.t_embedding_norm(timestep_embedding)

    if extra_pos_emb is not None:
        assert hidden_states.shape == extra_pos_emb.shape

    block_kwargs = {
        "rope_emb_L_1_1_D": rope_embedding.unsqueeze(1).unsqueeze(0),
        "adaln_lora_B_T_3D": adaln_lora,
        "extra_per_block_pos_emb": extra_pos_emb,
        "transformer_options": kwargs.get("transformer_options", {}),
    }
    if hidden_states.dtype is torch.float16:
        hidden_states = hidden_states.float()

    transformer_options = block_kwargs["transformer_options"]
    _STATS["calls"] += 1

    if not _STATS["keys_logged"]:
        _STATS["keys_logged"] = True
        if debug:
            print(f"[Anima TeaCache dbg] transformer_options keys: {sorted(k for k in transformer_options.keys())}")

    step_info = runtime.build_step_info(transformer_options)
    if step_info is None:
        _STATS["step_info_missing"] += 1
        if not torch.is_tensor(transformer_options.get("sigmas")):
            _STATS["sigmas_missing"] += 1
        if not torch.is_tensor(transformer_options.get("sampling_sigmas")):
            _STATS["sampling_sigmas_missing"] += 1
        if torch.is_tensor(transformer_options.get("sigmas")) and torch.is_tensor(transformer_options.get("sampling_sigmas")):
            _STATS["step_info_other"] += 1
        if _STATS["step_info_missing"] == 1:
            print(
                f"[Anima TeaCache] WARNING: step info missing -> CACHING DISABLED "
                f"(sigmas_tensor={torch.is_tensor(transformer_options.get('sigmas'))} "
                f"sampling_sigmas_tensor={torch.is_tensor(transformer_options.get('sampling_sigmas'))} "
                f"keys={sorted(k for k in transformer_options.keys())})"
            )
    else:
        transformer_options[_STEP_INFO_KEY] = step_info
        boundary = (
            runtime.schedule_key != step_info["schedule_key"]
            or (step_info["index"] == 0 and runtime.last_step_index != 0)
            or (runtime.last_step_index is not None and step_info["index"] < runtime.last_step_index)
        )
        if boundary:
            if _STATS["calls"] > 1:
                print_summary()
            _STATS["schedule_reset"] += 1

    layout = runtime.split_layout(hidden_states, transformer_options)
    if layout is None:
        _STATS["layout_missing"] += 1

    modulated_input = runtime.first_block_modulated_input(self, hidden_states, timestep_embedding, adaln_lora, extra_pos_emb)
    decision = runtime.decide(modulated_input, transformer_options)

    if decision.should_calc:
        original_hidden_states = hidden_states
        for block in self.blocks:
            hidden_states = block(hidden_states, timestep_embedding, context, **block_kwargs)
        runtime.commit_residual(decision, hidden_states - original_hidden_states)
        _STATS["full"] += 1
        branch = "FULL "
    else:
        hidden_states = runtime.reuse_residual(decision, hidden_states)
        _STATS["cached"] += 1
        branch = "CACHE"

    output = self.final_layer(hidden_states.to(context.dtype), timestep_embedding, adaln_lora_B_T_3D=adaln_lora)
    output = self.unpatchify(output)
    result = output[:, :, : orig_shape[-3], : orig_shape[-2], : orig_shape[-1]]

    elapsed = (time.perf_counter() - t0) * 1000.0
    if decision.should_calc:
        _STATS["full_time"] += elapsed
    else:
        _STATS["cached_time"] += elapsed

    if debug:
        if step_info is not None:
            idx = step_info["index"]
            total = step_info["total"]
            pct = step_info["percent"]
        else:
            idx, total, pct = -1, -1, -1.0
        dist = 0.0
        rel = -1.0
        sca = -1.0
        if runtime.entries:
            first_key = next(iter(runtime.entries))
            first_entry = runtime.entries[first_key]
            dist = first_entry.accumulated_distance
            rel = first_entry.last_relative_l1
            sca = first_entry.last_scaled
        print(
            f"[Anima TeaCache dbg] step={idx}/{total} pct={pct:.2f} {branch} {elapsed:.0f}ms "
            f"thresh={rel_l1_thresh:.3f}x{runtime.thresh_scale:.2f}={rel_l1_thresh * runtime.thresh_scale:.3f} "
            f"rel_l1={rel:.4f} scaled={sca:.4f} dist={dist:.3f} cache={cache_device}"
        )
    if step_info is not None and step_info["index"] == step_info["total"] - 1:
        print_summary()
    return result


def on_ui_settings():
    section = ("anima", "Anima")
    shared.opts.add_option(
        "anima_teacache_enabled",
        shared.OptionInfo(False, "[Anima] TeaCache: Enable", section=section).info("Cache and reuse Anima DiT blocks for faster sampling. Only affects Anima models."),
    )
    shared.opts.add_option(
        "anima_teacache_preset",
        shared.OptionInfo("Custom", "[Anima] TeaCache: Preset", gr.Dropdown, {"choices": list(PRESETS.keys())}, section=section).info("Preset overrides the three parameters below."),
    )
    shared.opts.add_option(
        "anima_teacache_rel_l1_thresh",
        shared.OptionInfo(0.05, "[Anima] TeaCache: Rel L1 Threshold", gr.Slider, {"minimum": 0.0, "maximum": 10.0, "step": 0.001}, section=section).info("Higher = faster but lower quality. Used only when Preset = Custom."),
    )
    shared.opts.add_option(
        "anima_teacache_start_percent",
        shared.OptionInfo(0.0, "[Anima] TeaCache: Start Percent", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, section=section).info("Used only when Preset = Custom."),
    )
    shared.opts.add_option(
        "anima_teacache_end_percent",
        shared.OptionInfo(1.0, "[Anima] TeaCache: End Percent", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, section=section).info("Used only when Preset = Custom."),
    )
    shared.opts.add_option(
        "anima_teacache_cache_device",
        shared.OptionInfo("cpu", "[Anima] TeaCache: Cache Device", gr.Dropdown, {"choices": ["cuda", "cpu"]}, section=section).info("cpu saves VRAM (recommended for low VRAM); cuda is faster when VRAM allows."),
    )
    shared.opts.add_option(
        "anima_teacache_highres_mult",
        shared.OptionInfo(1.0, "[Anima] TeaCache: High-Res Threshold Multiplier", gr.Slider, {"minimum": 1.0, "maximum": 6.0, "step": 0.1}, section=section).info(
            "When the latent resolution increases mid-run (SPEED etc.), multiply the threshold by this factor. "
            "Full-resolution steps have 3-5x larger relative_l1, so at 1.0 the cache can never hit there again. "
            "3.0 is the sweet spot for SPEED + UniPC. 1.0 = stock behaviour."
        ),
    )
    shared.opts.add_option(
        "anima_teacache_debug",
        shared.OptionInfo(False, "[Anima] TeaCache: Debug Log", section=section).info("Print per-step cache decisions and timings to console."),
    )


script_callbacks.on_ui_settings(on_ui_settings)
install()
