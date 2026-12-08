# Local patch — do not report upstream

This copy of `sdforgeneo-SPEED` is modified locally so that SPEED can drive
samplers that Forge keeps outside `k_diffusion.sampling`, in particular
`UniPC` and the `UniPC Adv` family from `extensions/uni-pc-advanced`.

Only `scripts/speed_sampler_extension.py` is touched.

## What was wrong

The original code looked the base solver up like this:

```python
sampler_fn = getattr(kds, f"sample_{sampler_name}", None)
if sampler_fn is None:
    sampler_fn = kds.sample_euler          # <-- silent degradation
```

`k_diffusion.sampling` has no `sample_unipc`, and it never will: Forge registers
UniPC with the callable `sd_samplers_extra.sample_unipc`, not with a
`sample_*` symbol. So selecting `UniPC` as the SPEED base sampler ran **plain
Euler** without printing a word, while the infotext still recorded the name you
picked. Every measurement taken that way was worthless.

## What changed

1. **`_list_samplers()`** now also offers the Forge-registered samplers that can
   be segmented, so `UniPC` and `UniPC Adv bh2` show up in the dropdown.
   Names are deduplicated case/punctuation-insensitively, because `Euler`
   (Forge) and `euler` (k-diffusion) are the same solver.
2. **`_extra_sampler_names()`** (new) collects those names. It is name based on
   purpose: probing a constructor would call `KDiffusionSampler.__init__`, which
   reads `shared.sd_model.forge_objects`, and no model is loaded while the UI is
   being built. Timestep-based samplers (`DDIM`, `PLMS`) and the alter set
   (`LCM`) are excluded because they are not `KDiffusionSampler` based.
3. **`_resolve_sampler_fn()`** (new) resolves a dropdown entry to the raw
   `fn(model, x, sigmas, ...)` SPEED needs, first through
   `k_diffusion.sampling`, then through `sd_samplers.find_sampler_config()` +
   `constructor(model).func`. **It raises instead of falling back to Euler.**
   A loud failure is the whole point: a silent one already cost a round of
   measurements.
4. `sample_speed()` prints one line to stderr when the Forge registry path is
   used, so the console shows which function is actually driving the segments.

## Revert

A pristine copy is next to the extensions directory:

```
F:\QWQ\_ext_backups\sdforgeneo-SPEED-<timestamp>\
```

Copy it back over `F:\QWQ\extensions\sdforgeneo-SPEED\` and restart the WebUI.
The backup is deliberately **outside** `extensions/` — a `.bak` folder inside it
would still be scanned and loaded twice.

## Known caveat — per-segment renormalisation

`sample_unipc` normalises `x` with `x / sqrt(1 + sigma_0**2)` on entry and
`x / marginal_alpha(sigma_end)` on exit. For a full trajectory those two are
consistent (the exit factor is ~1 because `sigma_end ~ 0`). Under SPEED the
sampler is called once per segment, so the pair is applied repeatedly.

Across a boundary the factors do cancel, because segment *n*'s exit uses the
sigma that segment *n+1* enters with. The exception is a transition point, where
SPEED patches `sigmas[step_idx]` with `t_tilde` *after* the segment has already
finished: the exit factor then uses the old sigma and the entry factor the new
one. The residual is a scale factor of
`sqrt(1 + sigma_old**2) / sqrt(1 + t_tilde**2)`, which should be close to 1
because `_expand_and_align_torch` aligns them — but if you see global brightness
or contrast drift at the segment boundary, this is the first suspect.

Flow-matching schedulers such as Anima's live in `sigma in [0, 1]`, where the
factor is even smaller, so the risk is lower there than for SDXL.