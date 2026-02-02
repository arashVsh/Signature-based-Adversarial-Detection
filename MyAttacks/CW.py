import math
import torch
import torch.nn.functional as F
from torch.optim import Adam

def targeted_cw_l2_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    target_class: int | torch.Tensor,
    device: torch.device,
    # ---- performance / success tradeoff ----
    confidence_threshold: float = 0.7,   # target softmax confidence (p)
    batch_success_threshold: float = 0.8, # early stop when fraction of batch succeeded
    max_binary_steps: int = 5,           # binary search steps for c
    max_opt_steps: int = 250,            # gradient steps per binary step (reduced for speed)
    learning_rate: float = 5e-3,         # optimizer lr
    initial_const: float = 1e-3,         # starting c (per-sample)
    abort_early: bool = True,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    check_interval: int = 10,            # how often to evaluate full batch
    num_restarts: int = 2,               # restarts to escape local minima
    init_noise_std: float = 1e-2,        # small noise to initialize w
    c_increase_factor: float = 10.0,     # increase when upper bound not found
    grad_clip: float = 1.0,
    seed: int | None = None,
):
    """
    Targeted C&W L2 attack (vectorized; active-sample optimization).
    Returns: (adv_images (B,C,H,W), final_confidences (B,), success_mask (B,))
    Notes:
      - Images expected in [0,1]
      - target_class: int or tensor (B,)
      - This version optimizes only on "active" samples each iteration to save memory/compute
      - Defaults favor speed; increase max_opt_steps/num_restarts for higher success
    """

    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    images = images.to(device)
    B = images.size(0)

    # prepare targets per-sample
    if isinstance(target_class, int):
        targets = torch.full((B,), target_class, device=device, dtype=torch.long)
    else:
        targets = target_class.to(device).long()

    # guard thresholds
    p = float(confidence_threshold)
    if not (0.0 < p < 1.0):
        raise ValueError("confidence_threshold must be in (0,1)")
    delta = math.log(p / (1.0 - p))  # used in logit margin computations

    # helper: inverse tanh -> w representation where x = 0.5*(tanh(w)+1)
    eps = 1e-6
    x_tanh = (images * 2.0) - 1.0
    x_tanh = torch.clamp(x_tanh, -1 + eps, 1 - eps)
    w_base = 0.5 * torch.log((1 + x_tanh) / (1 - x_tanh))  # shape (B,C,H,W)

    # global best tracking
    global_best_l2 = torch.full((B,), float("inf"), device=device)
    global_best_adv = images.clone().to(device)
    global_found = torch.zeros(B, dtype=torch.bool, device=device)

    # main restarts loop
    for restart_idx in range(max_restarts := num_restarts):
        # init w for this restart
        if init_noise_std > 0.0:
            noise = torch.randn_like(w_base, device=device) * float(init_noise_std)
            w_init = (w_base + noise).detach()
        else:
            w_init = w_base.detach().clone()

        # per-sample binary-search constants
        lower = torch.zeros(B, device=device)
        upper = torch.full((B,), 1e10, device=device)
        c = torch.full((B,), float(initial_const), device=device)

        # per-restart bests
        best_l2 = torch.full((B,), float("inf"), device=device)
        best_adv = images.clone().to(device)
        found_adv = torch.zeros(B, dtype=torch.bool, device=device)

        # binary-search loop
        for binary_step in range(max_binary_steps):
            # master w holds current params for all samples (no grad)
            w = w_init.clone().detach()

            prev_loss = float("inf")
            # iterative optimization on active subset
            for it in range(max_opt_steps):
                # active mask: not globally found and not found in this restart
                active_mask_bool = (~global_found) & (~found_adv)
                if not active_mask_bool.any():
                    break

                active_idx = torch.nonzero(active_mask_bool, as_tuple=True)[0]
                w_active = w[active_idx].clone().detach().requires_grad_(True)
                images_active = images[active_idx]
                targets_active = targets[active_idx]
                c_active = c[active_idx]

                optimizer = Adam([w_active], lr=learning_rate)
                optimizer.zero_grad()

                # reconstruct adv images for active set
                x_adv_active = 0.5 * (torch.tanh(w_active) + 1.0)  # (K,C,H,W)

                logits_active = model(x_adv_active)
                if logits_active.dim() == 1:
                    logits_active = logits_active.unsqueeze(0)

                # L2 distortion per active sample
                l2_active = torch.sum((x_adv_active - images_active) ** 2, dim=(1, 2, 3))

                # targeted margin (logsumexp over other classes - target_logit + delta)
                # mask target logit by setting it to -inf when computing other max
                batch_idx_act = torch.arange(x_adv_active.size(0), device=device)
                others = logits_active.clone()
                others[batch_idx_act, targets_active] = -1e9
                logsumexp_others = torch.logsumexp(others, dim=1)
                target_logits = logits_active[batch_idx_act, targets_active]
                violation = logsumexp_others - target_logits + delta
                f_val = torch.clamp(violation, min=0.0)

                loss_per_sample = l2_active + c_active * f_val
                loss = loss_per_sample.sum()
                loss.backward()

                # gradient clip + step
                torch.nn.utils.clip_grad_norm_([w_active], max_norm=grad_clip)
                optimizer.step()

                # scatter updated active params back into master w
                w = w.detach()
                w[active_idx] = w_active.detach()

                # abort_early heuristic (monitor active loss)
                if abort_early and it % (check_interval * 2) == 0:
                    loss_val = float(loss.item())
                    if loss_val > prev_loss * 0.9999:
                        break
                    prev_loss = loss_val

                # periodic full-batch eval to update bests and early stop
                if (it + 1) % check_interval == 0:
                    with torch.no_grad():
                        x_full = 0.5 * (torch.tanh(w) + 1.0)
                        logits_full = model(x_full)
                        if logits_full.dim() == 1:
                            logits_full = logits_full.unsqueeze(0)
                        probs_full = F.softmax(logits_full, dim=1)
                        batch_idx_full = torch.arange(B, device=device)
                        target_probs = probs_full[batch_idx_full, targets]
                        success_mask = target_probs >= p
                        success_rate = float(success_mask.float().mean().item())
                        l2_full = torch.sum((x_full - images) ** 2, dim=(1, 2, 3))

                        # update per-restart bests and global bests
                        improved = success_mask & (l2_full < best_l2)
                        if improved.any():
                            best_l2[improved] = l2_full[improved]
                            best_adv[improved] = x_full[improved].clone()
                            found_adv[improved] = True

                        improved_global = success_mask & (l2_full < global_best_l2)
                        if improved_global.any():
                            global_best_l2[improved_global] = l2_full[improved_global]
                            global_best_adv[improved_global] = x_full[improved_global].clone()
                            global_found[improved_global] = True

                        # early return if enough of batch succeeded
                        if success_rate >= batch_success_threshold:
                            ret_adv = x_full.detach().clone()
                            prefer_mask = global_found & (global_best_l2 < l2_full)
                            if prefer_mask.any():
                                ret_adv[prefer_mask] = global_best_adv[prefer_mask]
                            logits_ret = model(ret_adv)
                            if logits_ret.dim() == 1:
                                logits_ret = logits_ret.unsqueeze(0)
                            probs_ret = F.softmax(logits_ret, dim=1)
                            ret_probs = probs_ret[torch.arange(B, device=device), targets]
                            ret_success = ret_probs >= p
                            l2_dist = torch.sum((ret_adv - images) ** 2, dim=(1, 2, 3))
                            return ret_adv.clamp(clip_min, clip_max).detach(), ret_probs.detach(), ret_success.detach()

            # -- after optimization for this binary step: evaluate and update c via binary rule
            with torch.no_grad():
                x_adv = 0.5 * (torch.tanh(w) + 1.0)
                logits = model(x_adv)
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)
                probs = F.softmax(logits, dim=1)
                batch_idx = torch.arange(B, device=device)
                target_probs = probs[batch_idx, targets]
                success_per_sample = target_probs >= p
                l2_current = torch.sum((x_adv - images) ** 2, dim=(1, 2, 3))

                # update per-restart & global bests
                improved = success_per_sample & (l2_current < best_l2)
                if improved.any():
                    best_l2[improved] = l2_current[improved]
                    best_adv[improved] = x_adv[improved].clone()
                    found_adv[improved] = True

                improved_global = success_per_sample & (l2_current < global_best_l2)
                if improved_global.any():
                    global_best_l2[improved_global] = l2_current[improved_global]
                    global_best_adv[improved_global] = x_adv[improved_global].clone()
                    global_found[improved_global] = True

                # binary search c update (per-sample)
                upper = torch.where(success_per_sample, torch.minimum(upper, c), upper)
                lower = torch.where(~success_per_sample, torch.maximum(lower, c), lower)

                big_upper_mask = upper >= 1e9
                c = torch.where(
                    ~big_upper_mask, (lower + upper) / 2.0, c * float(c_increase_factor)
                )

        # end binary steps for this restart

    # -- after all restarts: assemble final result
    with torch.no_grad():
        final_adv = images.clone().to(device)
        prefer_mask = global_found
        if prefer_mask.any():
            final_adv[prefer_mask] = global_best_adv[prefer_mask]
        else:
            # fallback to last w_init -> reconstruct
            final_adv = 0.5 * (torch.tanh(w_init) + 1.0)

        logits_final = model(final_adv)
        if logits_final.dim() == 1:
            logits_final = logits_final.unsqueeze(0)
        probs_final = F.softmax(logits_final, dim=1)
        final_confidences = probs_final[torch.arange(B, device=device), targets]
        success_mask = final_confidences >= p

    return final_adv.clamp(clip_min, clip_max).detach(), final_confidences.detach(), success_mask.detach()
