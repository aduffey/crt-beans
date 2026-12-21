# AGENTS.md

## Project overview

`crt-beans` is a work-in-progress CRT simulation with two related implementations:

- The Python/NumPy/Taichi code in the repository root is the reference model and experimentation harness.
- `slang-shaders/` contains the production Vulkan GLSL shader passes and RetroArch/librashader presets.

Favor image quality, numerical correctness, and GPU performance. The project deliberately keeps its user-facing feature set and parameter set small.

## Repository map

- `sim_taichi.py`: reference pipeline and command-line entry point.
- `config.py`: reference-model defaults and supported modes.
- `common.py`: shared YUV/gamma/sRGB conversions (keep aligned with `slang-shaders/shaders/colorspace/conversions.inc`) and Taichi sampling helpers.
- `filtering.py`, `spot_sim.py`, `masking.py`, `diffusion.py`: simulation stages.
- `benchmark_shader.py`, `docs/benchmarking.md`: headless Vulkan RetroArch benchmarking and shader validation harness.
- `slang-shaders/*.slangp`: full and `-fast` preset pipelines; pass numbers and aliases are significant.
- `slang-shaders/system-presets/*.slangp`: `#reference`-based console and VGA presets (full and `-fast`) overriding base preset parameters.
- `slang-shaders/shaders/`: reusable `.slang` passes and `.inc` files, including `analog/` (RGB, S-Video, NTSC, linearize passes, and `chroma_carrier.inc`) and `colorspace/` (`conversions.inc`).
- `slang-shaders/shaders/docs/parameters.md`: user-facing shader parameter documentation.
- `test/`: automated reference-model and harness coverage (`test_simulation.py`, `test_benchmark_shader.py`, `test_luma_trap.py`, `test_resampling_and_quadrature.py`, `test_spot_horizontal.py`, `test_spot_integrals.py`) plus helper fixtures/scripts.
- `experiments/`: exploratory code and results; do not treat every file here as production code.
- `test-images/` (optional local/untracked directory when present) and root-level generated images/PDFs: visual references and local research artifacts. Do not modify, delete, or commit them unless the task explicitly requires it.

## Setup and verification

Use the locked `uv` environment and Python 3.12:

```sh
uv sync
uv run python -m unittest discover -s test -p 'test_*.py'
```

Run a focused test while iterating when practical, then run the complete suite before handing off changes:

```sh
uv run python -m unittest test.test_simulation.TestAnalogSimulation
```

There is no configured formatter or linter. Follow the surrounding style and keep unrelated formatting out of patches.

`masking.py` allocates module-level Taichi fields at import time, so `ti.init()` must execute before importing `masking`. Tests handle this by importing `sim_taichi` first.

For image-level checks, invoke the reference simulation at 1440x1080 (4:3) by default to match a CRT's aspect ratio. Full-resolution output is expensive, but smaller resolutions are not representative of the intended rendering. Note the CLI resolution argument order: `sim_taichi.py` takes `HEIGHT WIDTH`, while `benchmark_shader.py` takes `WIDTH HEIGHT`:

```sh
uv run python sim_taichi.py INPUT.png /tmp/crt-beans-output.png --output-resolution 1080 1440
```

Automated tests do not validate rendered Slang output. When `weston`, Flatpak RetroArch (`org.libretro.RetroArch`), `XDG_RUNTIME_DIR`, and a hardware Vulkan GPU are available, use `benchmark_shader.py` (see `docs/benchmarking.md`) for headless compilation, runtime, dimension, and throughput validation. Small `--warmup-frames`, `--short-frames`, `--long-frames`, and `--repeats 1` values work for a quick smoke test; full runs follow `docs/benchmarking.md`:

```sh
uv run python benchmark_shader.py slang-shaders/crt-beans-ntsc.slangp INPUT.png
```

Otherwise, validate shaders in another RetroArch- or librashader-compatible frontend if available. If none is available, say so in the handoff rather than claiming shader validation.

## Change guidelines

- Preserve parity between the reference model and the Slang implementation when changing shared algorithms, constants, defaults, or parameter meanings. Update both sides or document why they intentionally differ.
- Add or update focused unit tests for reference-model behavior. Numerical tests should check finite values, shapes, invariants, and tolerances rather than relying only on generated screenshots.
- Treat color spaces explicitly. Inputs are treated as native CRT gamma (`2.4`): analog stages (`filtering.py`, `to_yuv.slang`, `rgb.slang`, `svideo.slang`, and NTSC encode/decode passes) operate in gamma-encoded RGB/YUV and linearize at the end of the analog frontend (`linearize.slang`, `rgb.slang`, `svideo.slang`, `ntsc_decode_chroma_filter.slang`). Scanline, mask, and diffusion stages run in linear light, and output applies the selectable transfer function (`OutputGamma` / `output_gamma`: `srgb`, `2.2`, or `2.4`; defaults intentionally differ: `2.2` in Slang vs `'srgb'` in `config.py`). Do not introduce implicit gamma conversions.
- Keep hot shader paths efficient. Avoid extra passes, dependent texture reads, branches, or larger intermediate formats unless the quality gain is demonstrated.
- When changing a preset, recount `shaders`, keep every `shaderN` and its `filter_*N`, `wrap_modeN`, `scale_*N`, and `aliasN` settings aligned, verify references to earlier pass aliases, and keep full/`-fast` variants and `slang-shaders/system-presets/*.slangp` `#reference` overrides consistent.
- When adding or changing shader parameters, keep all sync points consistent: `slang-shaders/shaders/parameters_common.inc`, `slang-shaders/shaders/parameters_fast.inc` (matching `parameters_common.inc` except omitting `GlowSigma` and `GlowAmount`), `slang-shaders/shaders/analog/parameters_ntsc.inc` (which also duplicates `InterlacingType` and `OddFieldFirst`), inline `#pragma parameter` declarations in `slang-shaders/shaders/analog/rgb.slang` and `slang-shaders/shaders/analog/svideo.slang`, top-level and `system-presets/` `.slangp` files, `config.py` and `sim_taichi.py` CLI where applicable, and `slang-shaders/shaders/docs/parameters.md`.
- Preserve SPDX headers on shader/include files.
- Keep generated comparison images and experiment outputs out of a change unless they are requested evidence or intentional documentation assets.

## Slang architecture and constraints

See `.agents/skills/retroarch-slang/SKILL.md` (and its `references/`) for general RetroArch Slang / Vulkan GLSL rules and troubleshooting. Core constraints: `#pragma stage vertex` and `#pragma stage fragment`, descriptor set `0` with explicit bindings, at most one UBO and one push-constant block (≤128 bytes), standard vertex inputs (`Position` location 0, `TexCoord` location 1) and fragment output (`FragColor` location 0), size uniforms and explicit texel quantization over `gl_FragCoord`, and explicit formats, filters, wrap modes, and color spaces at every pass boundary.

Repository-specific shader contracts:

- **Packed integer scanline handoff**: `scanline_horizontal.slang` and `scanline_horizontal_zoh.slang` pack `(scaled_energy, width_rcp)` via `packHalf2x16` into `uvec4 FragColor` (`#pragma format R32G32B32A32_UINT`). `scanline_vertical.slang` and `scanline_vertical_output.slang` read this via `usampler2D` and `unpackHalf2x16`. Keep `filter_linear = false` across this pass boundary.
- **Paired scanline passes**: keep vertex logic, push constants, and `Rotation` aspect handling aligned between `scanline_horizontal.slang` and `scanline_horizontal_zoh.slang` (`#define FORCE_ZOH`), and keep push constants and vertex overscan transforms aligned between `scanline_vertical.slang` and `scanline_vertical_output.slang`.
- **Blue noise dimensions**: `composite_output.slang` assumes `BlueNoiseTex` is `64×64` (bitwise `& 63` wrap). Changing the texture size requires updating that shader.

## Working-tree hygiene

This repository may contain many untracked research documents, experiment outputs, and comparison images. They belong to the user. Inspect `git status --short` before and after work, do not clean the tree, and limit edits to files required by the task.

For releases, `release.sh NAME` packages only `slang-shaders/` into `NAME.zip`. Do not run it unless a release artifact is requested.
