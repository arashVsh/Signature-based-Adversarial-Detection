import torch
import torch.nn.functional as F


def targeted_apgd_attack(
    model,
    images,
    target_class,
    device,
    epsilon=0.1,
    init_eta=None,            # if None, set to 2*epsilon (paper default)
    momentum_alpha=0.75,     # momentum weight used in APGD (paper uses 0.75)
    max_iter=80,
    confidence_threshold=0.7,
    rho=0.75,                # success-rate threshold at checkpoints
):
    """
    Targeted APGD attack (ℓ∞) that returns the same objects as your PGD:
      perturbed, final_confidences, done_mask

    Behavior:
    - Uses momentum-like APGD update
    - Adaptive step halving at checkpoints; when halved, restarts from best seen
    - Freezes updates for samples that already reached confidence_threshold
    """

    batch_size = images.size(0)
    target_labels = torch.full((batch_size,), target_class, device=device, dtype=torch.long)

    if init_eta is None:
        eta = 2.0 * epsilon
    else:
        eta = float(init_eta)

    # initialize perturbed uniformly in the l-inf ball (like your PGD)
    perturbed = images + torch.empty_like(images).uniform_(-epsilon, epsilon)
    perturbed = torch.clamp(perturbed, 0.0, 1.0).detach()

    prev = perturbed.clone()  # x^{k-1} for momentum term

    # Track which samples have achieved the target
    done_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    final_confidences = torch.zeros(batch_size, device=device)

    # Track best seen perturbed per-sample (maximize target confidence)
    best_perturbed = perturbed.clone()
    with torch.no_grad():
        out = model(perturbed)
        probs = F.softmax(out, dim=1)
        best_confs = probs[:, target_class].clone()

    # checkpoint schedule (fractions) from the APGD paper
    p = [0.0, 0.22]
    while True:
        next_p = p[-1] + max(p[-1] - p[-2] - 0.03, 0.06)
        if next_p >= 1.0:
            break
        p.append(next_p)
    # convert to iteration indices (sorted unique, include final iter)
    checkpoints = sorted(list({int(round(frac * max_iter)) for frac in p}))
    # ensure 0 not included and last checkpoint is max_iter
    checkpoints = [c for c in checkpoints if c > 0]
    if checkpoints[-1] != max_iter:
        checkpoints.append(max_iter)

    # counters for "successful" updates since last checkpoint, per-sample
    incr_counts = torch.zeros(batch_size, device=device)
    total_counts = torch.zeros(batch_size, device=device)

    for it in range(1, max_iter + 1):
        perturbed.requires_grad_()
        outputs = model(perturbed)
        probs = F.softmax(outputs, dim=1)
        target_confs = probs[:, target_class].detach()

        # update done_mask & final_confidences for newly finished samples
        newly_done = (target_confs >= confidence_threshold) & (~done_mask)
        if newly_done.any():
            final_confidences[newly_done] = target_confs[newly_done]
            done_mask = done_mask | newly_done

        # update best per-sample if improved
        improved = target_confs > best_confs
        if improved.any():
            best_confs[improved] = target_confs[improved].detach()
            best_perturbed[improved] = perturbed[improved].detach()

        # If all done, we can break
        if done_mask.all():
            break

        # compute loss and gradient
        loss = F.cross_entropy(outputs, target_labels)
        grad = torch.autograd.grad(loss, perturbed)[0]  # d Loss / d x

        # PGD-targeted step in same direction as your PGD implementation (subtract sign(grad))
        grad_sign = grad.sign()

        # zero out gradients for finished samples (freeze them)
        grad_sign[done_mask] = 0.0

        # z^{k+1} = P_S(x^{k} - eta * sign(grad))   (targeted uses minus)
        z = perturbed - eta * grad_sign
        # projection onto l_inf ball and valid image range
        delta = torch.clamp(z - images, min=-epsilon, max=epsilon)
        z = torch.clamp(images + delta, 0.0, 1.0).detach()

        # momentum-like update:
        # x^{k+1} = P_S( x^k + alpha*(z - x^k) + (1-alpha)*(x^k - x^{k-1}) )
        candidate = perturbed + momentum_alpha * (z - perturbed) + (1.0 - momentum_alpha) * (perturbed - prev)
        # project candidate back to l_inf ball and image range
        delta_c = torch.clamp(candidate - images, min=-epsilon, max=epsilon)
        next_perturbed = torch.clamp(images + delta_c, 0.0, 1.0).detach()

        # Count per-sample whether this iteration increased the target confidence
        with torch.no_grad():
            out_next = model(next_perturbed)
            probs_next = F.softmax(out_next, dim=1)
            target_confs_next = probs_next[:, target_class].detach()

            increased = (target_confs_next > target_confs).float()
            # only consider samples not done yet when counting
            incr_counts += increased
            total_counts += (~done_mask).float()

        # shift prev/perturbed
        prev = perturbed.detach()
        perturbed = next_perturbed

        # Checkpoint handling: if we passed a checkpoint, evaluate halving condition(s)
        if it in checkpoints:
            # compute fraction of successful updates since last checkpoint per-sample
            # avoid division by zero
            frac_success = torch.zeros_like(incr_counts)
            mask_nonzero = total_counts > 0
            frac_success[mask_nonzero] = incr_counts[mask_nonzero] / total_counts[mask_nonzero]

            # Condition 1: fraction of successful updates < rho
            cond1 = (frac_success < rho)

            # Condition 2: stagnation: no improvement in best_confs since last checkpoint
            # We track stagnation simply by checking if any best_conf changed — if not, stagnation
            # For simplicity here, interpret stagnation if no sample improved best_conf in this interval
            # We'll implement per-sample version: stagnate if no improvement (i.e., total_counts>0 and incr_counts==0)
            cond2 = ( (total_counts > 0) & (incr_counts == 0) )

            # decide which samples to halve for (either cond1 or cond2)
            to_halve = (cond1 | cond2)

            if to_halve.any():
                # halve step size and restart those samples from their best seen point
                eta = eta / 2.0

                # restart perturbed & prev for samples that are not done and flagged to halve
                # we set both perturbed and prev to best_perturbed to focus search
                restart_mask = (~done_mask) & to_halve
                if restart_mask.any():
                    perturbed[restart_mask] = best_perturbed[restart_mask].clone()
                    prev[restart_mask] = best_perturbed[restart_mask].clone()

                # reset checkpoint counters for all samples
                incr_counts.zero_()
                total_counts.zero_()


    # After loop, fill final_confidences for samples that never reached threshold
    if not done_mask.all():
        with torch.no_grad():
            out_final = model(perturbed)
            probs_final = F.softmax(out_final, dim=1)
            target_confs_final = probs_final[:, target_class].detach()
        final_confidences[~done_mask] = target_confs_final[~done_mask]

    return perturbed, final_confidences, done_mask
