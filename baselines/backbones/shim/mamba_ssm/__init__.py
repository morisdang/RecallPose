"""Minimal shim: mamba_ssm is not installed here. Only selective_scan_fn is
needed by the C-MambaPose checkpoint; it is provided by the pure-PyTorch
reference algorithm (same math as mamba_ssm's selective_scan_ref)."""
__version__ = "shim-ref"
class Mamba:  # referenced at import time by my_model_dsk.py, never instantiated
    def __init__(self, *a, **k):
        raise RuntimeError("Mamba layer not available in shim")
