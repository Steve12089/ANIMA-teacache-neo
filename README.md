# anima-teacache

**English** | [中文](README.zh.md)

TeaCache for **Anima** on Forge Neo ([sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic), `neo` branch).

Ported from [ComfyUI-Anima-TeaCache](https://github.com/CocyNoric/ComfyUI-Anima-TeaCache). Caches and reuses the Anima DiT block residuals to skip part of the forward pass. Typical speedup **1.2x-2x** with minor quality loss.

## What it does

- Full port of the upstream runtime: same coefficient polynomial, same decision rule
- 9 presets, plus fully manual tuning
- **High-resolution threshold multiplier** for samplers that change the latent resolution mid-run (SPEED and similar). Without it the cache cannot hit at all after the resolution bump
- Saves draft/refiner style progressive runs as well
- Settings apply immediately, no restart needed
- Only activates on Anima models; every other architecture is untouched

## Install

1. Drop this folder into `extensions/`
2. Restart WebUI

## Usage

1. **Settings -> Anima**, enable **TeaCache: Enable**
2. Pick a **Preset**, or `Custom` and tune the three values yourself
3. Keep **Cache Device** on `cpu` for low VRAM (e.g. 2 GB); `cuda` is faster if you have room
4. Generate as usual

## Settings

| Setting | Range | Default | Description |
| --- | --- | --- | --- |
| Enable | on/off | off | Master switch |
| Preset | 10 entries | Custom | Loads threshold / start / end from a preset |
| Rel L1 Thresh | 0 - 3.0 | 0.20 | Distance threshold. Higher = faster = more quality risk |
| Start Percent | 0 - 1 | 0.0 | Skip caching before this fraction of the run |
| End Percent | 0 - 1 | 1.0 | Skip caching after this fraction of the run |
| Cache Device | cpu / cuda | cpu | Where the residual cache lives |
| Debug Log | on/off | off | One line per step, plus a per-run summary |
| Highres Mult | 1.0 - 6.0 | 1.0 | Threshold multiplier once the latent resolution grows. `1.0` = native behavior |

## Presets

| Sampler | Tier | Rel L1 | Start | End |
| --- | --- | --- | --- | --- |
| Euler a | Conservative | 1.0 | 0% | 100% |
| Euler a | Balanced | 1.5 | 0% | 100% |
| Euler a | Aggressive | 2.5 | 0% | 100% |
| ER SDE | Conservative | 0.15 | 0% | 100% |
| ER SDE | Balanced | 0.20 | 0% | 100% |
| ER SDE | Aggressive | 0.35 | 0% | 100% |
| Euler | Conservative | 0.05 | 0% | 100% |
| Euler | Balanced | 0.075 | 30% | 100% |
| Euler | Aggressive | 0.075 | 10% | 100% |

Euler a thresholds are high because ancestral samplers reinject noise every step. Deterministic samplers hit reliably at 0.05-0.075. If you want speed, prefer Euler or ER SDE over Euler a.

## Progressive-resolution samplers (SPEED etc.)

Set **Highres Mult** above `1.0`. Measured on SPEED + UniPC Adv bh2, order 2, 20 steps, 768x1024:

| Highres Mult | Low-res hits | Full-res hits | Total time |
| --- | --- | --- | --- |
| 1.0 | 9/13 | 1/7 | 4:30 |
| 3.0 | 9/13 | ~2/7 | 3:00 |

Roughly 1.5x over the same config with TeaCache off, and 1.7x over a 26-step ER SDE baseline (5:00).

Open the Debug Log and read the `scaled` values in the full-resolution segment. Use a multiplier high enough that a typical single step no longer exceeds the threshold on its own.

## Debugging

- Enable **Debug Log**: one line per step with the decision, timing, and the full distance arithmetic (`rel_l1`, `scaled`, accumulated `dist`, effective `thresh`)
- A summary is printed at the end of every run: `calls / full / cached (hit rate)`, plus `step_info_missing / layout_missing / schedule_reset / signature_reset` counters. These are what tell you why speedup did or did not appear
- `ANIMA_TEACACHE_DEBUG=1` is equivalent to the checkbox
- Counters reset after each summary, so every run reports only its own numbers

## Notes

- Higher threshold = faster = more quality risk. Start from a preset, then step up one tier at a time and look at the image
- The cache resets automatically when the sampler, step count, batch size or image size changes
- Combined with SPEED the gains add rather than multiply, since both target part of the same redundancy. Suggested order: fix SPEED delta first, then the TeaCache threshold, then Highres Mult
- `Highres Mult` has no upstream TeaCache equivalent; it only matters for progressive-resolution samplers

## License

Same as upstream. If a `LICENSE` file is present in this repository, it takes precedence; otherwise MIT.