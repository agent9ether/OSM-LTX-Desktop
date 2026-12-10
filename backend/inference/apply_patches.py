"""CUDA patches + SageAttention SDPA wrap (gated). Call after CUDA alloc env is set."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_sdpa_wrapped = False


def apply_patches(*, smart_app_control_on: bool = False) -> bool:
    """Apply Linux CUDA monkey-patches and optionally wrap SDPA with SageAttention.

    SageAttention stays gated on ``USE_SAGE_ATTENTION`` (default ``"1"``). Returns
    whether the wrap is enabled after import/setup (False if the env is off, Windows
    Smart App Control blocks it, or sageattention fails to load). A second call does
    not wrap SDPA again.
    """
    global _sdpa_wrapped
    if smart_app_control_on:
        # Before the patch imports below pull in ltx-core: its VAE kernels use Triton even
        # when SageAttention is off, and SAC blocks the .pyd files Triton builds.
        from inference.triton_block import block_triton_import

        if not block_triton_import():
            logger.warning(
                "Smart App Control is on but Triton was already imported; "
                "VAE kernels may still hit blocked Triton files."
            )
    # LLM: bumping ltx-core / ltx-pipelines (backend/pyproject.toml) MUST re-verify
    # every import below. These monkey-patch private ltx-core / ltx-pipelines /
    # safetensors symbols. Delete-first: drop a patch if upstream now includes the
    # fix (see that file's "Remove once ..." docstring). Callers must set
    # PYTORCH_CUDA_ALLOC_CONF before importing torch; Darwin mps_prebuilt_ext /
    # MPS_SDPA_SKIP_CALIBRATION must run before this function (patches transitively
    # import mps_sdpa).
    import inference.patches.safetensors_metadata_fix as _safetensors_metadata_fix  # pyright: ignore[reportUnusedImport]  # Remove once safetensors supports read-only mmap
    del _safetensors_metadata_fix
    import inference.patches.gemma_assets_positional_read as _gemma_assets_positional_read  # pyright: ignore[reportUnusedImport]  # Remove once GemmaAssets.from_single_file reads the packed text encoder without mmap and Windows generates without an access violation (LTX-Desktop#203)
    del _gemma_assets_positional_read
    import inference.patches.pinned_pool_fix as _pinned_pool_fix  # pyright: ignore[reportUnusedImport]  # Remove once ltx-core alloc_buffer does not report pinned-host failure as CUDA VRAM OOM (LTX-Desktop#141)
    del _pinned_pool_fix
    import inference.patches.diffusion_stage_cache as _diffusion_stage_cache  # pyright: ignore[reportUnusedImport]  # EXPERIMENTAL: remove once DiffusionStage caches/reuses identical builds upstream
    del _diffusion_stage_cache
    import inference.patches.gguf_resident_transformer as _gguf_resident_transformer  # pyright: ignore[reportUnusedImport]  # OSM: packed GGUF transformers stay resident instead of streaming
    del _gguf_resident_transformer
    import inference.patches.gguf_lora_adapters as _gguf_lora_adapters  # pyright: ignore[reportUnusedImport]  # OSM: LoRAs run unfused on packed GGUF transformer layers
    del _gguf_lora_adapters
    import inference.patches.gguf_text_encoder as _gguf_text_encoder  # pyright: ignore[reportUnusedImport]  # OSM: load packed GGUF Gemma text encoders
    del _gguf_text_encoder
    import inference.patches.diffvae_decode_vram as _diffvae_decode_vram  # pyright: ignore[reportUnusedImport]  # Remove once upstream decode tiling is confirmed sufficient (E1)
    del _diffvae_decode_vram
    import inference.patches.natten_libnatten_gate as _natten_libnatten_gate  # pyright: ignore[reportUnusedImport]  # Remove once ltx-core natten_available checks HAS_LIBNATTEN
    del _natten_libnatten_gate
    import inference.patches.diffusion_interrupt as _diffusion_interrupt  # pyright: ignore[reportUnusedImport]  # Remove once ltx-pipelines denoiser/loop accepts an interrupt callback
    del _diffusion_interrupt
    import inference.patches.nag_cross_attention as _nag_cross_attention  # pyright: ignore[reportUnusedImport]  # EXPERIMENTAL: remove once ltx-core supports a negative text context in the distilled path
    del _nag_cross_attention

    use_sage_attention = os.environ.get("USE_SAGE_ATTENTION", "1") == "1"
    if not use_sage_attention:
        return False
    if smart_app_control_on:
        # SageAttention launches Triton kernels. Triton compiles unsigned .pyd files at
        # run time, which Smart App Control blocks. Plain torch SDPA needs no such code.
        logger.warning(
            "Windows Smart App Control is on and blocks the unsigned code that "
            "SageAttention and Triton build at run time. SageAttention and torch.compile "
            "are off; generation uses the default attention and runs slower."
        )
        return False
    if _sdpa_wrapped:
        return True

    try:
        from sageattention import sageattn  # type: ignore[reportMissingImports]
        import torch.nn.functional as F

        from inference.sage_sdpa import build_sage_sdpa

        patched_sdpa = build_sage_sdpa(sageattn, F.scaled_dot_product_attention)  # type: ignore[reportUnknownArgumentType]
        F.scaled_dot_product_attention = patched_sdpa
        _sdpa_wrapped = True
        logger.info("SageAttention enabled - attention operations will be faster")
        return True
    except ImportError:
        logger.warning("SageAttention not installed - using default attention")
        return False
    except Exception:
        logger.warning("Failed to enable SageAttention", exc_info=True)
        return False
