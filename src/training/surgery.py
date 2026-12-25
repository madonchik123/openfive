"""OpenAI Five-style model 'surgery' (arXiv:1912.06680 Appendix B).

Copies all overlapping weights from an older checkpoint into a wider/updated model
(e.g., new hero/item vocab rows or expanded hidden dimensions) so training continues
instead of restarting from scratch after a Dota patch or model upgrade.
"""
from __future__ import annotations

import torch


def transfer_weights(src_state: dict[str, torch.Tensor], dst_model: torch.nn.Module) -> dict[str, str]:
    dst_state = dst_model.state_dict()
    report: dict[str, str] = {}
    with torch.no_grad():
        for name, dst_t in dst_state.items():
            if name not in src_state:
                report[name] = "new"
                continue
            src_t = src_state[name]
            if src_t.shape == dst_t.shape:
                dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                report[name] = "exact"
            elif src_t.ndim == dst_t.ndim:
                slices = tuple(slice(0, min(s, d)) for s, d in zip(src_t.shape, dst_t.shape))
                dst_t[slices].copy_(src_t[slices].to(device=dst_t.device, dtype=dst_t.dtype))
                report[name] = f"partial {tuple(src_t.shape)}->{tuple(dst_t.shape)}"
            else:
                report[name] = f"skipped_ndim {tuple(src_t.shape)}!={tuple(dst_t.shape)}"
    return report
