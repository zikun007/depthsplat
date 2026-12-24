"""DepthSplat package root.

`src` is imported as a regular package (`python -m src.main`, `from src.*`),
so bytecode caches can be redirected with `PYTHONPYCACHEPREFIX` without
namespace-package resolution quirks.
"""
