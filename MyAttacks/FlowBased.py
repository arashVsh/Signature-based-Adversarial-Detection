import torch
import torch.nn.functional as F


def _make_base_grid(B, H, W, device, align_corners=True):
    # grid in [-1, 1] with shape [B, H, W, 2]
    ys = torch.linspace(-1, 1, H, device=device)
    xs = torch.linspace(-1, 1, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([xx, yy], dim=-1)  # [H, W, 2], order: (x, y)
    return base.unsqueeze(0).repeat(B, 1, 1, 1)  # [B, H, W, 2]


def _tv_loss(flow):
    # flow is in pixel units, [B, H, W, 2]
    dx = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dy = flow[:, 1:, :, :] - flow[:, :-1, :, :]
    return dx.pow(2).mean() + dy.pow(2).mean()


def targeted_spatial_attack_batch(
    model,
    images,
    target_class: int,
    device: torch.device,
    max_flow_px=2.0,  # max displacement in pixels (L∞ per axis)
    step_size_px=0.5,  # per-iter step in pixel units
    max_iter=80,
    tv_lambda=0.01,  # smoothness weight
    confidence_threshold=0.7,
    padding_mode="reflection",  # "zeros" | "border" | "reflection"
):
    """
    Targeted 'stAdv'-style attack that learns a small, smooth displacement field.
    Returns (perturbed, final_confidences, done_mask) matching your PGD signature.
    """
    model.eval()
    images = images.to(device)
    B, C, H, W = images.shape
    target_labels = torch.full((B,), int(target_class), device=device, dtype=torch.long)

    # Base sampling grid in [-1, 1]
    base_grid = _make_base_grid(B, H, W, device, align_corners=True)  # [B,H,W,2]

    # Flow in *pixel* units; we’ll normalize it to [-1,1] grid space each step
    flow = torch.zeros((B, H, W, 2), device=device, dtype=images.dtype, requires_grad=True)
    flow.requires_grad_(True)

    # Track which samples are done
    done_mask = torch.zeros(B, dtype=torch.bool, device=device)
    final_confidences = torch.zeros(B, device=device)

    # Normalization factor from pixels -> grid units (align_corners=True)
    # grid_x = 2 * x_px / (W - 1), grid_y = 2 * y_px / (H - 1)
    px2grid_x = 2.0 / (W - 1)
    px2grid_y = 2.0 / (H - 1)

    for it in range(max_iter):
        flow.requires_grad_(True)

        # Normalize pixel flow to grid space and build grid
        flow_grid = torch.empty_like(flow)
        flow_grid[..., 0] = flow[..., 0] * px2grid_x  # x
        flow_grid[..., 1] = flow[..., 1] * px2grid_y  # y
        grid = base_grid + flow_grid  # [B,H,W,2], (x,y) order

        # Sample the warped image
        # align_corners=True to match our normalization
        perturbed = F.grid_sample(
            images, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True
        )

        outputs = model(perturbed)
        probs = F.softmax(outputs, dim=1)
        target_confs = probs[:, target_class]

        # mark newly done
        newly_done = (target_confs >= confidence_threshold) & (~done_mask)
        done_mask = done_mask | newly_done
        final_confidences[newly_done] = target_confs[newly_done]

        if done_mask.all():
            # all samples reached the target confidence
            perturbed = perturbed.detach()
            break

        # Cross-entropy toward target class + TV smoothness on flow
        cls_loss = F.cross_entropy(outputs, target_labels, reduction="none")
        # zero-out finished samples in the cls component to avoid further movement
        cls_loss = torch.where(done_mask, torch.zeros_like(cls_loss), cls_loss)
        loss = cls_loss.mean() + tv_lambda * _tv_loss(flow)

        # Optimize flow with signed gradient step in *pixel* space
        grad = torch.autograd.grad(loss, flow, retain_graph=False, create_graph=False)[
            0
        ]

        with torch.no_grad():
            # Zero gradients for finished samples
            grad[done_mask] = 0.0

            # Signed step in pixel units
            flow = flow - step_size_px * grad.sign()

            # Project per-pixel displacement to L∞ bound in pixels
            flow[..., 0].clamp_(-max_flow_px, max_flow_px)  # x
            flow[..., 1].clamp_(-max_flow_px, max_flow_px)  # y

        flow.requires_grad_(False)

        if it == max_iter - 1:
            # For any sample that never reached confidence threshold
            final_confidences[~done_mask] = target_confs[~done_mask]

    # Recompute perturbed for the final flow (if we exited by max_iter)
    if "perturbed" not in locals():
        flow_grid = torch.empty_like(flow)
        flow_grid[..., 0] = flow[..., 0] * px2grid_x
        flow_grid[..., 1] = flow[..., 1] * px2grid_y
        grid = base_grid + flow_grid
        perturbed = F.grid_sample(
            images, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True
        ).detach()

    return perturbed, final_confidences.detach(), done_mask.detach()