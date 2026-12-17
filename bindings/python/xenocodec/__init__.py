from .torch_v3 import (
    XenoV3Linear,
    XenoV3SpearSwiGLUFFN,
    detect_isa,
    load_xeno_v3_lib,
    pack_bf16_storage,
    repack_all_xeno_v3,
    spear_exp_pareto_fast,
    spear_exp_pareto_prec,
    spear_mhc_sinkhorn,
    spear_rmsnorm,
    spear_softmax,
    spear_v3_swiglu,
    unpack_bf16_storage,
    verify_all_xeno_v3_bit_exact,
)

from .checkpoint import load_xeno_checkpoint, save_xeno_checkpoint
from .safetensors_bridge import compress_safetensors, decompress_safetensors
from .vault import freivalds_fingerprint_f61, sign_file, verify_file

__version__ = "1.0.1"

__all__ = [
    "__version__",
    "XenoV3Linear",
    "XenoV3SpearSwiGLUFFN",
    "compress_safetensors",
    "decompress_safetensors",
    "detect_isa",
    "freivalds_fingerprint_f61",
    "load_xeno_checkpoint",
    "load_xeno_v3_lib",
    "pack_bf16_storage",
    "repack_all_xeno_v3",
    "save_xeno_checkpoint",
    "sign_file",
    "spear_exp_pareto_fast",
    "spear_exp_pareto_prec",
    "spear_mhc_sinkhorn",
    "spear_rmsnorm",
    "spear_softmax",
    "spear_v3_swiglu",
    "unpack_bf16_storage",
    "verify_all_xeno_v3_bit_exact",
    "verify_file",
]
