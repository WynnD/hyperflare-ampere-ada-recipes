# Custom SM80/SM86/SM89 CUDA Kernels

Place custom Ampere (`sm_80`, `sm_86`) and Ada Lovelace (`sm_89`) CUDA C++
sources (`.cu`, `.cuh`) in this directory when FlashInfer, Triton, or
cuBLAS/cuBLASLt cannot express the required fusion, quantization format, or
CUDA-graph-safe layout.

Guidelines:
- Keep Python wrappers under `hyperflare_ampere_ada_recipes/components/` and
  compile lazily (for example with `torch.utils.cpp_extension.load` + `ninja`)
  so `recipe.py` and `parameters.py` remain offline-importable without CUDA.
- Include any packaged kernel sources in `[tool.setuptools.package-data]` in
  `pyproject.toml` if they are shipped inside the wheel.
- Cooperative kernels must tolerate Helios runtime grid clamping
  (`COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`) unless the algorithm
  fundamentally requires a fixed grid.
