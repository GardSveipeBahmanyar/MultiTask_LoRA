import torch.nn as nn  


def _linear_forward_flops(m: nn.Linear) -> int:
    # Matmul ~ in*out mult + in*out add => ~2*in*out
    return 2 * m.in_features * m.out_features

def _distribution_overhead_flops(action_dim: int, include_entropy_kl: bool = True) -> int:
    # Grovt overslag for Normal log_prob + (evt) entropy/KL per dim
    return (13 if include_entropy_kl else 8) * action_dim

def _estimate_lora_overhead(m: nn.Module, in_features: int, out_features: int) -> tuple[int, int]:
    """
    Estimer LoRA-kost: ekstra A/B-projeksjoner (in->r og r->out).
    Returnerer (forward_extra, backward_extra).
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
        # Forward for LoRA-stien
        fwd = 2 * (in_features * r + r * out_features)

        # Backward ~ 2x forward for LoRA-stien (input-grad + vekt-grad for A/B hvis trenbare)
        trainable_A = cand_A is not None and any(p.requires_grad for p in cand_A.parameters())
        trainable_B = cand_B is not None and any(p.requires_grad for p in cand_B.parameters())
        if trainable_A or trainable_B:
            bwd = 4 * (in_features * r + r * out_features)
        else:
            # Om LoRA er fryst (sjelden): kun input-grad via LoRA-sti
            bwd = 2 * (in_features * r + r * out_features)

    return fwd, bwd

def get_flop_estimate(
    model,
    *,
    action_dim: int | None = None,
    include_distribution: bool = True
):
    """
    FLOPs per sample for SB3 ActorCriticPolicy (Meta-World, kontinuerlig kontrol):
      - Teller nn.Linear (features + mlp_extractor + action_net + value_net)
      - Tar med (valgfritt) Gaussian-distribusjons-overhead (log_prob/entropy/KL)
      - Tar høyde for LoRA A/B-projeksjoner om de finnes
      - Backward:
          * Alltid input-grad for hvert Linear-lag
          * Vekt-grad kun hvis base-vekten i laget er trenbar
          * LoRA-backward kommer i tillegg (egen sti)
    Returnerer (forward_flop, backward_flop, total_flop_per_sample, meta)
    """
    policy = model.policy
    forward_flop = 0
    backward_flop = 0

    for m in policy.modules():
        if isinstance(m, nn.Linear):
            base = _linear_forward_flops(m)
            forward_flop += base

            # Backward for base-linear:
            # - input-grad betales alltid
            backward_flop += base
            # - vekt-grad betales kun hvis base-vekta er trenbar
            has_trainable_base_weight = hasattr(m, "weight") and getattr(m, "weight").requires_grad
            if has_trainable_base_weight:
                backward_flop += base

            # LoRA-overhead (om tilstede)
            lora_fwd, lora_bwd = _estimate_lora_overhead(m, m.in_features, m.out_features)
            forward_flop  += lora_fwd
            backward_flop += lora_bwd

    # Distribusjonsoverhead for kontinuerlig policy
    if include_distribution:
        if action_dim is None:
            try:
                action_dim = int(model.action_space.shape[0])
            except Exception:
                action_dim = 0
        if action_dim and action_dim > 0:
            forward_flop += _distribution_overhead_flops(action_dim, include_entropy_kl=True)

    total = forward_flop + backward_flop
    breakdown = {
        "has_lora": any("lora" in name.lower() for name, _ in policy.named_parameters()),
        "action_dim": action_dim if action_dim is not None else -1,
    }
    return int(forward_flop), int(backward_flop), int(total), breakdown

