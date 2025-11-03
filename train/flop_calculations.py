import torch.nn as nn


def _linear_forward_flops(m: nn.Linear) -> int:
    # Matmul ~ in*out mult + in*out add => ~2*in*out
    base = 2 * m.in_features * m.out_features
    # Include bias add if present
    if m.bias is not None:
        base += m.out_features
    return base

def _linear_backward_flops(m: nn.Linear) -> int:
    # dX always (~2*in*out)
    base = 2 * m.in_features * m.out_features
    # dW only if the weight is trainable
    if getattr(m, "weight", None) is not None and m.weight.requires_grad:
        base += 2 * m.in_features * m.out_features
    # dbias if the bias is trainable
    if getattr(m, "bias", None) is not None and m.bias.requires_grad:
        base += m.out_features
    return base

def _distribution_overhead_flops(action_dim: int, include_entropy_kl: bool = True) -> tuple[int, int]:
    # Rough estimate for Normal log_prob (+ optional entropy/KL) per dim
    # We assume forward ≈ backward in magnitude.
    fwd = (13 if include_entropy_kl else 8) * action_dim
    bwd = fwd
    return fwd, bwd

def _estimate_lora_overhead(m: nn.Module, in_features: int, out_features: int) -> tuple[int, int]:
    """
    Estimate LoRA cost: extra A/B projections (in->r and r->out).
    Returns (forward_extra, backward_extra).
    """
    fwd = 0
    bwd = 0

    cand_A = getattr(m, "lora_A", None) or getattr(m, "A", None) or getattr(m, "lora_down", None)
    cand_B = getattr(m, "lora_B", None) or getattr(m, "B", None) or getattr(m, "lora_up", None)

    def _rank_from_module(mod):
        try:
            w = getattr(mod, "weight", None)
            if w is not None and hasattr(w, "shape"):
                return int(min(w.shape))
        except Exception:
            pass
        return None

    r = None
    if cand_A is not None:
        r = _rank_from_module(cand_A)
    if r is None and cand_B is not None:
        r = _rank_from_module(cand_B)

    if r is not None and r > 0:
        # Forward cost for LoRA
        fwd = 2 * (in_features * r + r * out_features)

        # Backward ~ 2x forward for LoRA (input-grad + weight-grad for A/B if trainable)
        trainable_A = cand_A is not None and any(p.requires_grad for p in cand_A.parameters())
        trainable_B = cand_B is not None and any(p.requires_grad for p in cand_B.parameters())
        if trainable_A or trainable_B:
            bwd = 4 * (in_features * r + r * out_features)
        else:
            # If LoRA is frozen: only input grad via the LoRA path
            bwd = 2 * (in_features * r + r * out_features)

    return fwd, bwd

def get_flop_estimate(
    model,
    *,
    action_dim: int | None = None,
    include_distribution: bool = True
):
    """
    Estimates FLOPs per sample for SB3 ActorCriticPolicy (Meta-World, continuous control):
      - Counts nn.Linear layers (features + mlp_extractor + action_net + value_net)
      - Includes (optionally) Gaussian distribution overhead (log_prob/entropy/KL)
      - Accounts for LoRA A/B projections if present

    Backward:
      * Always input-grad for each Linear
      * Weight-grad only if the base weight in the layer is trainable
      * LoRA backward is added on top (separate path)

    Returns (forward_flop, backward_flop, total_flop_per_sample, meta)
    """
    policy = model.policy
    forward_flop = 0
    backward_flop = 0

    for m in policy.modules():
        if isinstance(m, nn.Linear):
            # Base Linear
            base_fwd = _linear_forward_flops(m)
            forward_flop += base_fwd

            base_bwd = _linear_backward_flops(m)
            backward_flop += base_bwd

            # LoRA overhead
            lora_fwd, lora_bwd = _estimate_lora_overhead(m, m.in_features, m.out_features)
            forward_flop  += lora_fwd
            backward_flop += lora_bwd

    # Distribution overhead for continuous policy
    if include_distribution:
        if action_dim is None:
            try:
                action_dim = int(model.action_space.shape[0])
            except Exception:
                action_dim = 0
        if action_dim and action_dim > 0:
            dfwd, dbwd = _distribution_overhead_flops(action_dim, include_entropy_kl=True)
            forward_flop += dfwd
            backward_flop += dbwd

    total = forward_flop + backward_flop
    breakdown = {
        "has_lora": any("lora" in name.lower() for name, _ in policy.named_parameters()),
        "action_dim": action_dim if action_dim is not None else -1,
    }
    return int(forward_flop), int(backward_flop), int(total), breakdown
