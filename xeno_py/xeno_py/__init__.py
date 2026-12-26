# xeno_py — XENO lossless codec for numpy / safetensors / vector search.
from .v7 import (compress_bf16, decompress_bf16, compress_bf16_v7, decompress_bf16_v7,
                 decompress_bf16_into, lib)
from .tensors import save, load
from .vectordb import VectorDB
from .xpv4 import XPv4Index, XPv4Mmap
from .vocab_horizon import VocabHorizon, XenoVHStats
from .exact_kv import orthogonal_rotate, XPv4PrivateIndex, XenoExactKVHead
from .pack_store import (
    SealedPackManifest,
    PackVerificationError,
    UnvalidatedPackError,
    deduplicate_shared_shards,
    PackProcessGuard,
    evaluate_smoke_gate,
)
from .tage_ras import (
    GeometricTagePredictor,
    StructuralRas,
    TageRasDrafter,
)
from .ds41_jewels import (
    SplitNibbleCertHead,
    OcoDepthCalibrator,
    MoeTetrisAllocator,
    NumericQuarantineGuard,
    NumericalFaultError,
)
from .loop_runtime import (
    LoopSpec,
    KVSlotSpec,
    StateSlotSpec,
    CacheLayout,
    StateCheckpoints,
    DepthSortedBatch,
    DepthHeadConfig,
    DepthHead,
    DepthNamespacedRadixKVCache,
    split3_bf16,
    gemv_split3_bf16,
)
from .fitq2 import (
    FITQ2_CODES,
    Fitq2FormatError,
    Fitq2Reader,
    Fitq2Writer,
    logical_weights_sha256_v2,
    quantize_a8_blocks,
    quantize_linear_fitq2,
    heal_s_row_fitq2,
)
from .ratio_model import Bf16RatioEstimate, predict_bf16_ratio
from .hkv_tier import (
    TomographyAllocator,
    ZeroStateL1ExitGate,
    DirectIOL4Archive,
    HorizonTieredKVCache,
)
from .lastkv import (
    LastKVConfig,
    LastKVCache,
    LastKVAttention,
    LastKVStack,
)
from .deltanet import (
    deltanet_decode_step,
    deltanet_verify_chunk,
    deltanet_state_xor,
    DeltaNetStateVault,
    rmsnorm_1pw,
    patch_qwen35_deltanet,
)
from .zipkv import (
    XENO_FP8_E5M2,
    XENO_FP8_E4M3,
    SplitZipBf16Codec,
    SplitZipFp8Codec,
    AdaCodeBf16Codec,
    ZipSlabKVCache,
    ZipKvPageBox,
    ZipKvBnbStats,
    build_zipkv_page_box,
    zipkv_attend_nibble12,
    zipkv_attend_bnb_nibble12,
)
from . import native
# xeno_inf est le pont PyTorch (couche lineaire compressee) : il ne doit PAS
# conditionner l'import du codec lui-meme, sinon `pip install xenocodec` sans
# torch de ~2 Go casse `import xeno_py`. On garde des noms utilisables qui
# levent une erreur explicite au lieu d'un ImportError a la collecte.
try:  # pragma: no cover - depend de l'environnement
    from .xeno_inf import XenoInfLinear, replace_linear_with_xeno, load_spear_lib
except ImportError as _exc:  # torch (ou libxeno_spear_v3) absent
    _TORCH_ERR = _exc

    def _needs_torch(*_a, **_k):
        raise ImportError(
            "xeno_py est installe sans PyTorch : cette API (XenoInfLinear, "
            "replace_linear_with_xeno, load_spear_lib) exige `pip install torch`. "
            f"Cause d'origine : {_TORCH_ERR}"
        )

    XenoInfLinear = replace_linear_with_xeno = load_spear_lib = _needs_torch

__all__ = [
    "compress_bf16",
    "decompress_bf16",
    "compress_bf16_v7",
    "decompress_bf16_v7",
    "decompress_bf16_into",
    "save",
    "load",
    "VectorDB",
    "XPv4Index",
    "XPv4Mmap",
    "VocabHorizon",
    "XenoVHStats",
    "orthogonal_rotate",
    "XPv4PrivateIndex",
    "XenoExactKVHead",
    "SealedPackManifest",
    "PackVerificationError",
    "UnvalidatedPackError",
    "deduplicate_shared_shards",
    "PackProcessGuard",
    "evaluate_smoke_gate",
    "GeometricTagePredictor",
    "StructuralRas",
    "TageRasDrafter",
    "SplitNibbleCertHead",
    "OcoDepthCalibrator",
    "MoeTetrisAllocator",
    "NumericQuarantineGuard",
    "NumericalFaultError",
    "LoopSpec",
    "KVSlotSpec",
    "StateSlotSpec",
    "CacheLayout",
    "StateCheckpoints",
    "DepthSortedBatch",
    "DepthHeadConfig",
    "DepthHead",
    "DepthNamespacedRadixKVCache",
    "split3_bf16",
    "gemv_split3_bf16",
    "FITQ2_CODES",
    "Fitq2FormatError",
    "Fitq2Reader",
    "Fitq2Writer",
    "logical_weights_sha256_v2",
    "quantize_a8_blocks",
    "quantize_linear_fitq2",
    "heal_s_row_fitq2",
    "Bf16RatioEstimate",
    "predict_bf16_ratio",
    "TomographyAllocator",
    "ZeroStateL1ExitGate",
    "DirectIOL4Archive",
    "HorizonTieredKVCache",
    "LastKVConfig",
    "LastKVCache",
    "LastKVAttention",
    "LastKVStack",
    "deltanet_decode_step",
    "deltanet_verify_chunk",
    "deltanet_state_xor",
    "DeltaNetStateVault",
    "rmsnorm_1pw",
    "patch_qwen35_deltanet",
    "XENO_FP8_E5M2",
    "XENO_FP8_E4M3",
    "SplitZipBf16Codec",
    "SplitZipFp8Codec",
    "AdaCodeBf16Codec",
    "ZipSlabKVCache",
    "ZipKvPageBox",
    "ZipKvBnbStats",
    "build_zipkv_page_box",
    "zipkv_attend_nibble12",
    "zipkv_attend_bnb_nibble12",
    "lib",
    "native",
    "XenoInfLinear",
    "replace_linear_with_xeno",
    "load_spear_lib",
]
__version__ = "0.4.1"
