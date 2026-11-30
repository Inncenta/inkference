"""Custom Metal kernels (mx.fast.metal_kernel). Sources marked 'port of' come from MIT-licensed projects
(Ollama, mlx-lm); some layouts follow Strata's designs. See NOTICE."""
import os

_DISABLED = {s.strip() for s in os.environ.get("INKFERENCE_FAST_DISABLE", "").split(",") if s.strip()}


def enabled(name: str) -> bool:
    """False when INKFERENCE_FAST_DISABLE lists this kernel (or 'all'): callers then use the reference op."""
    return "all" not in _DISABLED and name not in _DISABLED


_PLACEHOLDER: list = []
_SIZES: dict = {}


def size_input(*values: int):
    """A cached int32 array holding sizes a kernel reads at run time (row counts), so prefill kernels do not
    compile a new template variant for every prompt length."""
    import mlx.core as mx
    if values not in _SIZES:
        _SIZES[values] = mx.array(list(values), dtype=mx.int32)
        mx.eval(_SIZES[values])
    return _SIZES[values]


def placeholder():
    """A bindable one-element input for kernel inputs that a variant does not read, built once. A fresh
    mx.zeros per call would add a fill launch each time (about 350 per decoded token)."""
    import mlx.core as mx
    if not _PLACEHOLDER:
        _PLACEHOLDER.append(mx.zeros((1,), dtype=mx.float32))
        mx.eval(_PLACEHOLDER[0])
    return _PLACEHOLDER[0]
