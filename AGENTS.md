# Working on Hyperflare Ampere & Ada Recipes

Hyperflare Ampere & Ada Recipes
(`local-inference-lab/hyperflare-ampere-ada-recipes`) is a standalone community
repository for NVIDIA Ampere (`SM80`, `SM86`) and Ada Lovelace (`SM89`) model
recipes, reusable CUDA-graph-safe model components, custom CUDA kernels, and
tests targeting [Hyperflare](https://github.com/NVIDIA/hyperflare-inference)
(Flare / Helios).

## Required setup, commit review, and prose rules

On entering a clone or worktree, and after pulling changes, read this file,
[docs/design-review.md](docs/design-review.md), and
[.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md). Enable
`.githooks/commit-msg` per
[hook installation](docs/design-review.md#hook-installation) while preserving
any active hooks, and complete the staged-diff review before every commit.

Every commit must carry a DCO `Signed-off-by:` trailer (`git commit -s`) and
never add `Co-Authored-By:` lines. Apply
[.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md) to all
documentation, comments, docstrings, names, errors, commits, PRs, issue
comments, plans, and reports. Track unresolved recipe and component work in
[docs/TODO.txt](docs/TODO.txt).

## Scope, architecture, and boundaries

- **Standalone repository:** Depend on `ignition[prepare]` from
  `NVIDIA/hyperflare-inference` and standard Ampere/Ada libraries (PyTorch,
  Triton, FlashInfer, `humming-kernels`, CUTLASS/CuTe DSL, `cuda-python`,
  `ninja`, `einops`). Do not depend on or import `hyperflare_recipes` from
  `local-inference-lab/hyperflare-recipes`.
- **Target architectures:** Target NVIDIA Ampere (`SM80`, `SM86`) and Ada
  Lovelace (`SM89`) directly. Do not add interchangeable backend abstractions
  or non-NVIDIA/CPU execution paths.
- **Helios invariants:** Follow the architectural principles in
  [`NVIDIA/hyperflare-inference/docs/core-principles.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/core-principles.md):
  Python prepares and captures static CUDA graphs; Rust (`flare run CORE`)
  serves with zero Python callbacks, eager fallback, runtime compilation,
  recapture, or steady-state GPU allocation. New captured-graph operation
  families or changed Helios operation contracts require prior explicit
  approval from project owner Luke Alonso (`lalonso@gmail.com`).
- **Offline declarations:** Keep `hyperflare_ampere_ada_recipes/parameters.py`,
  `hyperflare_ampere_ada_recipes/recipes/__init__.py`, and each recipe's
  `recipe.py` free of PyTorch, Triton, FlashInfer, and CUDA imports so
  `ignition-ampere-ada --help`, checkpoint resolution, and offline planning
  run without a GPU.
- **Explicit configuration:** Never read environment variables as feature
  toggles, tuning overrides, or debug switches; configuration belongs in
  `RecipeParameters`, `config.toml`, or CLI flags. Test opt-in variables
  (such as `FLARE_RUN_CUDA_TESTS`) must not alter code under test.
- **Cooperative-grid portability:** Cooperative kernels must tolerate Helios
  runtime grid clamping (`COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`) by
  deriving partitions from `gridDim`/`tl.num_programs` and recording only their
  true minimum SM floor in `min_compute_sms`, reserving
  `COOPERATIVE_GRID_POLICY_FIXED` strictly for algorithms that cannot survive
  grid reduction.

## CUDA kernel and model optimization authorship

Claude Opus, Fable, Sonnet, and Haiku models are not reliable for low-level
kernel changes in this project. Do not use them to design or implement
low-level CUDA kernels (CUDA C++, PTX, CuTe DSL, Triton) or changes to
existing model fusion and GPU execution optimizations (projection packing,
fused arithmetic, stream overlap, scratch aliasing in optimized model paths),
and do not incorporate their generated changes to those mechanisms through
another contributor or agent. General PyTorch modeling, recipe integration,
checkpoint loading, frontend processing, preparation orchestration, CLI/runtime
work, tests, and documentation are permitted outside those restricted
mechanisms.

## Build, export, and test

```sh
uv sync --extra test
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
```

GPU tests skip unless `FLARE_RUN_CUDA_TESTS=1`; multi-GPU TP tests also require
`FLARE_RUN_TP_CUDA_TESTS=1` and assigned `CUDA_VISIBLE_DEVICES`. Serve exported
cores with the native `flare` binary (`flare run CORE`); treat
`ignition-ampere-ada debug-serve` as diagnostic only.
