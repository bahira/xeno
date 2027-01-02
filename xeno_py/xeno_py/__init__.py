# xeno_py — XENO lossless codec for numpy / safetensors / vector search.
import importlib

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
    HotColdVocabPlan,
    logical_weights_sha256_v2,
    quantize_a8_blocks,
    quantize_linear_fitq2,
    heal_s_row_fitq2,
    compute_cauchy_schwarz_scales,
    block_ldlq_hessian_quantize,
    refit_svh_hessian,
    split_hot_cold_vocab,
    eval_hot_cold_vocab,
)
from .ratio_model import Bf16RatioEstimate, predict_bf16_ratio
from .hkv_tier import (
    TomographyAllocator,
    ZeroStateL1ExitGate,
    DirectIOL4Archive,
    HorizonTieredKVCache,
    StoreTicket,
    AsyncL4StorePipeline,
)
from .anchorkv import (
    AnchorKVPlan,
    AnchorKVSessionVault,
    compute_breakeven_spacing,
    plan_anchor_layers,
    cascade_cost,
)
from .lastkv import (
    LastKVConfig,
    LastKVCache,
    LastKVAttention,
    LastKVStack,
)
from .deltanet import (
    XENO_DN_EDIT_AFFINE,
    XENO_DN_EDIT_NORM_PRESERVED,
    deltanet_decode_step,
    deltanet_verify_chunk,
    deltanet_tree_verify,
    deltanet_tree_commit,
    deltanet_state_xor,
    deltanet_state_edit,
    DeltaNetStateEdit,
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
    FragPackBf16Tile,
    fragpack_bf16_encode,
    fragpack_bf16_decode,
    fragpack_attend_f32,
)
from .dinkelbach import (
    DinkelbachIndex,
    DinkelbachResult,
    solve_affine_dinkelbach,
    solve_quadratic_dinkelbach,
)
from . import native
# xeno_inf est le pont PyTorch (couche lineaire compressee) : on le charge
# paresseusement via PEP 562 (__getattr__) afin que `import xeno_py` et
# `import xeno_py.dyadic_kv` restent strictement sans torch, meme quand PyTorch
# est installe dans l'environnement.
_LAZY_TORCH_EXPORTS = ("XenoInfLinear", "replace_linear_with_xeno", "load_spear_lib")
_LAZY_KV_GAUGE_EXPORTS = (
    "FP4_G16_BLOCK_BYTES",
    "FP4_G16_GROUP",
    "Q3_BLOCK_BYTES",
    "Q3_GROUP",
    "XGC1_FLAG_CENTER_MU",
    "XGC1_FLAG_HAS_BOS",
    "XGC1_HDR_SIZE",
    "XGC1_KNOWN_FLAGS",
    "XGC1_MAGIC",
    "XGC1_VERSION",
    "XGV1_FLAG_K",
    "XGV1_FLAG_V",
    "XGV1_HDR_SIZE",
    "XGV1_MAGIC",
    "XGV1_MAX_DIM",
    "XGV1_MAX_RECORDS",
    "XGV1_REC_HDR_SIZE",
    "XGV1_VERSION",
    "CartridgeLayer",
    "CartridgeMeta",
    "ComposedCartridge",
    "KvCodecId",
    "Xgv1Record",
    "Xgv1Table",
    "block_rot_fwd",
    "block_rot_inv",
    "codec_bpe",
    "compose_cartridges",
    "crc32c",
    "e2m1_dequant",
    "e2m1_g16_pack",
    "e2m1_g16_unpack",
    "e2m1_quant",
    "e4m3_scale_pack",
    "e4m3_scale_unpack",
    "f16_bits_to_f32",
    "f32_to_f16_bits",
    "identity_a_restore",
    "pack_cartridge",
    "q2_spear_quant_dequant",
    "q3_gauss_pack",
    "q3_gauss_unpack",
    "q4_spear_quant_dequant",
    "rope_apply",
    "rope_unwind",
    "shift_rope_prefix",
    "shift_rope_prefix_rot",
    "unpack_cartridge",
    "xgv1_deserialize",
    "xgv1_serialize",
)
_LAZY_DFLASH_EXPORTS = (
    "STOP_MAX_POS",
    "STOP_N_FEAT",
    "JsonShadowSuffixDrafter",
    "SurvivalStopModel",
    "q_age_relax",
    "regime_draft_temp",
    "survival_choose_depth",
    "survival_predict",
)
_LAZY_ENGRAM_ASYNC_EXPORTS = (
    "XENO_EA_MAX_LANES",
    "XENO_EA_MAX_QUEUE",
    "XENO_EA_MAX_BATCH_SLOTS",
    "XENO_EA_PRIO_PREFETCH",
    "XENO_EA_PRIO_URGENT",
    "XENO_EA_BACKEND_SYNC_WIN32",
    "XENO_EA_BACKEND_POSIX_PTHREAD",
    "XENO_EA_BACKEND_LINUX_IO_URING",
    "EngramAsyncError",
    "EngramQueueFullError",
    "EngramPoolClosedError",
    "EngramBatchTimeoutError",
    "EngramBatchNotFoundError",
    "EngramWorkItem",
    "EngramAsyncStats",
    "EngramBatchResult",
    "EngramPriorityScheduler",
    "load_xeno_fp8_lib",
)
_LAZY_CPU_RUNTIME_EXPORTS = (
    "CpuTopology",
    "ThreadProbeSample",
    "AutoTuneResult",
    "ActiveVocabShortlist",
    "parse_cgroup_v2_max",
    "parse_cgroup_v1_quota",
    "parse_proc_cgroup_v2_path",
    "parse_proc_cgroup_v1_cpu_path",
    "parse_cpulist",
    "parse_cpuinfo_physical",
    "parse_memavailable_bytes",
    "detect_cpu_topology",
    "select_best_thread_sample",
    "autotune_cpu",
    "inward_page_range",
    "is_ascii_shortlist_token",
)


def __getattr__(name: str):
    if name == "kv_gauge":
        mod = importlib.import_module(".kv_gauge", __name__)
        globals()["kv_gauge"] = mod
        return mod
    if name in _LAZY_KV_GAUGE_EXPORTS:
        mod = importlib.import_module(".kv_gauge", __name__)
        globals()["kv_gauge"] = mod
        for sym in _LAZY_KV_GAUGE_EXPORTS:
            globals()[sym] = getattr(mod, sym)
        return globals()[name]
    if name == "dflash_tree":
        mod = importlib.import_module(".dflash_tree", __name__)
        globals()["dflash_tree"] = mod
        return mod
    if name in _LAZY_DFLASH_EXPORTS:
        mod = importlib.import_module(".dflash_tree", __name__)
        globals()["dflash_tree"] = mod
        for sym in _LAZY_DFLASH_EXPORTS:
            globals()[sym] = getattr(mod, sym)
        return globals()[name]
    if name == "engram_async":
        mod = importlib.import_module(".engram_async", __name__)
        globals()["engram_async"] = mod
        return mod
    if name in _LAZY_ENGRAM_ASYNC_EXPORTS:
        mod = importlib.import_module(".engram_async", __name__)
        globals()["engram_async"] = mod
        for sym in _LAZY_ENGRAM_ASYNC_EXPORTS:
            globals()[sym] = getattr(mod, sym)
        return globals()[name]
    if name == "cpu_runtime":
        mod = importlib.import_module(".cpu_runtime", __name__)
        globals()["cpu_runtime"] = mod
        return mod
    if name in _LAZY_CPU_RUNTIME_EXPORTS:
        mod = importlib.import_module(".cpu_runtime", __name__)
        globals()["cpu_runtime"] = mod
        for sym in _LAZY_CPU_RUNTIME_EXPORTS:
            globals()[sym] = getattr(mod, sym)
        return globals()[name]
    if name == "xeno_inf":
        mod = importlib.import_module(".xeno_inf", __name__)
        globals()["xeno_inf"] = mod
        return mod
    if name in _LAZY_TORCH_EXPORTS:
        try:  # pragma: no cover - depend de l'environnement
            mod = importlib.import_module(".xeno_inf", __name__)
        except ImportError as _exc:  # torch (ou libxeno_spear_v3) absent
            _err = _exc

            def _needs_torch(*_a, **_k):
                raise ImportError(
                    "xeno_py est installe sans PyTorch : cette API (XenoInfLinear, "
                    "replace_linear_with_xeno, load_spear_lib) exige `pip install torch`. "
                    f"Cause d'origine : {_err}"
                )

            return _needs_torch
        for sym in _LAZY_TORCH_EXPORTS:
            globals()[sym] = getattr(mod, sym)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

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
    "HotColdVocabPlan",
    "logical_weights_sha256_v2",
    "quantize_a8_blocks",
    "quantize_linear_fitq2",
    "heal_s_row_fitq2",
    "compute_cauchy_schwarz_scales",
    "block_ldlq_hessian_quantize",
    "refit_svh_hessian",
    "split_hot_cold_vocab",
    "eval_hot_cold_vocab",
    "Bf16RatioEstimate",
    "predict_bf16_ratio",
    "TomographyAllocator",
    "ZeroStateL1ExitGate",
    "DirectIOL4Archive",
    "HorizonTieredKVCache",
    "StoreTicket",
    "AsyncL4StorePipeline",
    "AnchorKVPlan",
    "AnchorKVSessionVault",
    "compute_breakeven_spacing",
    "plan_anchor_layers",
    "cascade_cost",
    "LastKVConfig",
    "LastKVCache",
    "LastKVAttention",
    "LastKVStack",
    "XENO_DN_EDIT_AFFINE",
    "XENO_DN_EDIT_NORM_PRESERVED",
    "deltanet_decode_step",
    "deltanet_verify_chunk",
    "deltanet_tree_verify",
    "deltanet_tree_commit",
    "deltanet_state_xor",
    "deltanet_state_edit",
    "DeltaNetStateEdit",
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
    "FragPackBf16Tile",
    "fragpack_bf16_encode",
    "fragpack_bf16_decode",
    "fragpack_attend_f32",
    "DinkelbachIndex",
    "DinkelbachResult",
    "solve_affine_dinkelbach",
    "solve_quadratic_dinkelbach",
    "lib",
    "native",
    "kv_gauge",
    *_LAZY_KV_GAUGE_EXPORTS,
    "dflash_tree",
    *_LAZY_DFLASH_EXPORTS,
    "engram_async",
    *_LAZY_ENGRAM_ASYNC_EXPORTS,
    "cpu_runtime",
    *_LAZY_CPU_RUNTIME_EXPORTS,
    "XenoInfLinear",
    "replace_linear_with_xeno",
    "load_spear_lib",
]
__version__ = "0.4.1"
