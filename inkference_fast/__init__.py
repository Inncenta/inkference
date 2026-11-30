"""Fast path for Inkling 2 Mini: the inkference_ref model with hot operations replaced by custom Metal kernels.

inkference_ref stays the oracle. Every kernel here has a reference fallback, and any kernel can be switched off
with INKFERENCE_FAST_DISABLE=name1,name2 (or =all) for A/B tests and bisection.
"""
