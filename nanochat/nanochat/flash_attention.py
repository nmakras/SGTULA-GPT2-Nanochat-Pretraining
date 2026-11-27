"""
GEMINI: Unified Flash Attention interface with automatic FA3 -> FA2 -> SDPA switching.

Priority order:
  1. FA3 (Hopper sm90 via HF kernels / flash_attn_interface, bf16)
  2. FA2 (Ampere/Ada sm80+ via flash_attn, bf16/fp16)
  3. PyTorch SDPA (universal fallback with sliding-window & KV-cache support)

Usage:
    from nanochat.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import os
from types import SimpleNamespace
import torch
import torch.nn.functional as F


def _load_flash_attention_3():
    """Try to load Flash Attention 3 (requires Hopper GPU, sm90)."""
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        # FA3 kernels are compiled for Hopper (sm90) only
        if major != 9:
            return None
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        try:
            from kernels import get_kernel
            return get_kernel("varunneal/flash-attention-3").flash_attn_interface
        except Exception:
            import flash_attn_interface
            return flash_attn_interface
    except Exception:
        return None


def _load_flash_attention_2():
    """Try to load Flash Attention 2 on Ampere+ GPUs (sm80+, e.g. A100/L40)."""
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major < 8:
            return None
        from flash_attn import flash_attn_func as _fa2_func
        from flash_attn import flash_attn_with_kvcache as _fa2_kvcache
        return SimpleNamespace(
            flash_attn_func=_fa2_func,
            flash_attn_with_kvcache=_fa2_kvcache,
        )
    except Exception:
        return None


_fa3 = _load_flash_attention_3()
_fa2 = _load_flash_attention_2()
HAS_FA3 = _fa3 is not None
HAS_FA2 = _fa2 is not None

# Override for testing: set to 'fa3', 'fa2', 'sdpa', or None (auto)
_override_impl = None


def _resolve_use_fa3():
    """Decide once whether to use FA3, based on availability, override, and dtype."""
    if _override_impl == "fa3":
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl in ("fa2", "sdpa"):
        return False
    if HAS_FA3:
        from nanochat.common import COMPUTE_DTYPE
        return COMPUTE_DTYPE == torch.bfloat16
    return False


def _resolve_use_fa2():
    """ Decide whether to use FA2 when FA3 is unavailable."""
    if _override_impl == "fa2":
        assert HAS_FA2, "Cannot override to FA2: not available on this hardware"
        return True
    if _override_impl in ("fa3", "sdpa") or _resolve_use_fa3():
        return False
    if HAS_FA2:
        from nanochat.common import COMPUTE_DTYPE
        return COMPUTE_DTYPE in (torch.bfloat16, torch.float16)
    return False


USE_FA3 = _resolve_use_fa3()
USE_FA2 = _resolve_use_fa2()
_backend = "FA3" if USE_FA3 else ("FA2" if USE_FA2 else "SDPA")


def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    # Full context, same length
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    if Tq == 1:
        if window >= 0 and window < Tk:
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Explicit mask for sliding window / chunk inference
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """Flash Attention for training (no KV cache). Expects (B, T, H, D)."""
    if _override_impl != "sdpa":
        if USE_FA3:
            out = _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
            return out[0] if isinstance(out, tuple) else out
        if USE_FA2 or _override_impl == "fa2":
            return _fa2.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1)):
    """Flash Attention with in-place KV cache across FA3, FA2, and SDPA."""
    if _override_impl != "sdpa":
        if USE_FA3:
            out = _fa3.flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
                causal=causal, window_size=window_size,
            )
            return out[0] if isinstance(out, tuple) else out
        if USE_FA2 or _override_impl == "fa2":
            return _fa2.flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
                causal=causal, window_size=window_size,
            )

    B, T_new, H, D = q.shape
    pos = cache_seqlens[0].item()

    if k is not None and v is not None:
        k_cache[:, pos:pos + T_new, :, :] = k
        v_cache[:, pos:pos + T_new, :, :] = v

    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa)
    return y_sdpa.transpose(1, 2)


flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
