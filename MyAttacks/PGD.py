import torch
import torch.nn.functional as F


def targeted_pgd_attack(
    model,
    images,
    target_class,
    device,
    epsilon=0.04,
    alpha=0.01,
    max_iter=80,
    confidence_threshold=0.7,
):

    batch_size = images.size(0)
    target_labels = torch.full(
        (batch_size,), target_class, device=device, dtype=torch.long
    )

    perturbed = images + torch.empty_like(images).uniform_(-epsilon, epsilon)
    perturbed = torch.clamp(perturbed, 0, 1).detach()

    # Track which samples have achieved the target
    done_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    final_confidences = torch.zeros(batch_size, device=device)

    for iter in range(max_iter):
        perturbed.requires_grad_()
        outputs = model(perturbed)
        probs = F.softmax(outputs, dim=1)
        target_confs = probs[:, target_class]

        # Update done_mask for samples with sufficient confidence
        newly_done = (target_confs >= confidence_threshold) & (~done_mask)
        done_mask = done_mask | newly_done
        final_confidences[newly_done] = target_confs[newly_done]

        if done_mask.all():
            break

        loss = F.cross_entropy(outputs, target_labels)

        grad = torch.autograd.grad(loss, perturbed)[0]

        # Gradient step only for unfinished samples
        grad_sign = grad.sign()
        grad_sign[done_mask] = 0  # zero out grads for finished samples

        perturbed = perturbed - alpha * grad_sign

        # ℓ∞ projection
        delta = torch.clamp(perturbed - images, min=-epsilon, max=epsilon)
        perturbed = (images + delta).detach()
        perturbed = torch.clamp(perturbed, 0, 1)

    # For any sample that never reached confidence threshold
    final_confidences[~done_mask] = target_confs[~done_mask]

    return perturbed, final_confidences, done_mask
