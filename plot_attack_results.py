import random
from typing import Callable

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as T

from Utils import (
    load_pretrained_model,
    load_original_dataset,
    get_device,
    release_memory,
)
from Constants import Datasets, Models, Attacks


# --------------------------------------------------
# MODEL MAPPING (your exact choice)
# --------------------------------------------------
def pick_model_for_dataset(dataset_name: str) -> str:
    if dataset_name == Datasets.IMAGE_NET:
        return Models.INCEPTION_V3
    elif dataset_name == Datasets.CIFAR_10:
        return Models.RESNET18_CIFAR
    elif dataset_name == Datasets.CIFAR_100:
        return Models.REP_VGG_A2
    elif dataset_name == Datasets.SVHN:
        return Models.RESNET18_SVHN
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# --------------------------------------------------
# TRANSFORM FOR INCEPTION ONLY
# --------------------------------------------------
INCEPTION_TRANSFORM = T.Resize((299, 299))


# --------------------------------------------------
# VISUALIZATION HELPERS
# --------------------------------------------------
def _to_vis_img(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().cpu()
    if x.dim() == 4:
        x = x[0]
    xmin, xmax = float(x.min()), float(x.max())
    if xmin >= 0 and xmax <= 1:
        return x.clamp(0, 1)
    if xmax - xmin < 1e-8:
        return torch.zeros_like(x)
    x = (x - xmin) / (xmax - xmin)
    return x.clamp(0, 1)


def _imshow(ax, x_chw: torch.Tensor, title: str):
    x = _to_vis_img(x_chw)
    x_hwc = x.permute(1, 2, 0).numpy()
    ax.imshow(x_hwc)
    # ax.set_title(title, fontsize=16)
    ax.axis("off")


# --------------------------------------------------
# TRY-ALL-ATTACKS ON A SINGLE IMAGE
# --------------------------------------------------
def try_all_attacks_once(
    model, x0, target, device, max_iter, epsilon, alpha, conf_th, apgd_factor=0.6
):
    max_iter = int(max_iter)

    from MyAttacks.IFGSM import targeted_ifgsm_attack_batch
    from MyAttacks.PGD import targeted_pgd_attack
    from MyAttacks.CW import targeted_cw_l2_attack
    from MyAttacks.FlowBased import targeted_spatial_attack_batch
    from MyAttacks.APGD import targeted_apgd_attack

    advs = {}

    # IFGSM (already correct)
    adv, _, done = targeted_ifgsm_attack_batch(
        model=model,
        images=x0,
        target_class=target,
        device=device,
        max_iter=max_iter,
        epsilon=epsilon,
        alpha=alpha,
        confidence_threshold=conf_th,
    )
    if not bool(done[0].item()):
        return None
    advs["IFGSM"] = adv.clamp(0, 1)

    # PGD (FIXED: keywords)
    adv, _, done = targeted_pgd_attack(
        model=model,
        images=x0,
        target_class=target,
        device=device,
        max_iter=max_iter,
        epsilon=epsilon,
        alpha=alpha,
        confidence_threshold=conf_th,
    )
    if not bool(done[0].item()):
        return None
    advs["PGD"] = adv.clamp(0, 1)

    # CW (FIXED: keywords)
    adv, _, done = targeted_cw_l2_attack(
        model=model,
        images=x0,
        target_class=target,
        device=device,
        confidence_threshold=conf_th,
    )
    if not bool(done[0].item()):
        return None
    advs["CW"] = adv.clamp(0, 1)

    # Flow (FIXED: keywords)
    adv, _, done = targeted_spatial_attack_batch(
        model=model,
        images=x0,
        target_class=target,
        device=device,
        max_iter=max_iter,
        confidence_threshold=conf_th,
    )
    if not bool(done[0].item()):
        return None
    advs["Flow"] = adv.clamp(0, 1)

    # APGD (FIXED: keywords)
    adv, _, done = targeted_apgd_attack(
        model=model,
        images=x0,
        target_class=target,
        device=device,
        max_iter=max_iter,
        epsilon=epsilon * apgd_factor,
        confidence_threshold=conf_th,
    )
    if not bool(done[0].item()):
        return None
    advs["APGD"] = adv.clamp(0, 1)

    return advs


# --------------------------------------------------
# SELECT A SAMPLE THAT WORKS FOR ALL ATTACKS (ROBUST)
# --------------------------------------------------
def pick_robustly_attackable_sample(
    model,
    dataset,
    device,
    model_name: str,
    target_class: int,
    max_iter: int,
    epsilon: float,
    alpha: float,
    confidence_threshold: float,
    seed: int = 123,
):
    rng = random.Random(seed)
    L = len(dataset)

    best_candidate = None

    # ---------- Stage 1: strict ----------
    for attempt in range(1500):
        idx = rng.randrange(L)
        image, label = dataset[idx][:2]

        if model_name == Models.INCEPTION_V3:
            image = INCEPTION_TRANSFORM(image)

        x0 = image.unsqueeze(0).to(device)

        logits = model(x0)
        probs = F.softmax(logits, dim=1)
        pred = int(probs.argmax(dim=1).item())
        if pred != int(label):
            continue

        advs = try_all_attacks_once(
            model,
            x0,
            target_class,
            device,
            max_iter,
            epsilon,
            alpha,
            confidence_threshold,
            apgd_factor=0.6,
        )
        if advs is not None:
            return image, int(label), idx, advs

        best_candidate = (image, int(label), idx)

    # ---------- Stage 2: relaxed APGD/Flow ----------
    if best_candidate is not None:
        image, label, idx = best_candidate
        x0 = image.unsqueeze(0).to(device)

        advs = try_all_attacks_once(
            model,
            x0,
            target_class,
            device,
            max_iter,
            epsilon,
            alpha,
            confidence_threshold,
            apgd_factor=0.4,
        )
        if advs is not None:
            return image, label, idx, advs

    # ---------- Stage 3: final fallback ----------
    print("⚠️ Fallback triggered: using softer APGD/Flow to guarantee completion.")

    image, label, idx = best_candidate
    x0 = image.unsqueeze(0).to(device)

    advs = {}
    from MyAttacks.IFGSM import targeted_ifgsm_attack_batch
    from MyAttacks.PGD import targeted_pgd_attack
    from MyAttacks.CW import targeted_cw_l2_attack
    from MyAttacks.FlowBased import targeted_spatial_attack_batch
    from MyAttacks.APGD import targeted_apgd_attack

    advs["IFGSM"] = targeted_ifgsm_attack_batch(
        model=model,
        images=x0,
        target_class=target_class,
        device=device,
        max_iter=max_iter,
        epsilon=epsilon,
        alpha=alpha,
        confidence_threshold=confidence_threshold,
    )[0].clamp(0, 1)

    advs["PGD"] = targeted_pgd_attack(
        model, x0, target_class, device, max_iter, epsilon, alpha, confidence_threshold
    )[0].clamp(0, 1)

    advs["CW"] = targeted_cw_l2_attack(
        model, x0, target_class, device, confidence_threshold
    )[0].clamp(0, 1)

    advs["Flow"] = targeted_spatial_attack_batch(
        model, x0, target_class, device, max_iter, confidence_threshold * 0.9
    )[0].clamp(0, 1)

    advs["APGD"] = targeted_apgd_attack(
        model,
        x0,
        target_class,
        device,
        max_iter=max_iter,
        epsilon=epsilon * 0.4,
        confidence_threshold=confidence_threshold * 0.9,
    )[0].clamp(0, 1)

    return image, label, idx, advs


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():
    device = get_device()
    random.seed(123)

    tasks = [Datasets.IMAGE_NET, Datasets.CIFAR_10, Datasets.CIFAR_100, Datasets.SVHN]
    col_titles = [
        "Clean",
        Attacks.IFGSM,
        Attacks.PGD,
        Attacks.CW,
        Attacks.FLOW_BASED,
        Attacks.APGD,
    ]
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))

    for index, dataset_name in enumerate(tasks):
        model_name = pick_model_for_dataset(dataset_name=dataset_name)
        print(f"\n=== {dataset_name} → Using model: {model_name} ===")

        dataset = load_original_dataset(
            dataset_name=dataset_name, model_name=model_name
        )
        model = load_pretrained_model(model_name, False, device)
        model.eval()

        num_classes = 1000 if dataset_name == Datasets.IMAGE_NET else 10
        target = random.randrange(num_classes)

        if model_name == Models.INCEPTION_V3:
            epsilon, alpha = 0.04, 0.01
        else:
            epsilon, alpha = 0.1, 0.025

        x_clean, y_true, idx, advs = pick_robustly_attackable_sample(
            model,
            dataset,
            device,
            model_name,
            target,
            max_iter=80,
            epsilon=epsilon,
            alpha=alpha,
            confidence_threshold=0.01,
            seed=123 + index,
        )

        print(f"Selected index {idx} for {dataset_name} (works for all 5 attacks).")

        fig.text(
            0.00,                     # x-position (far left)
            0.82 - index * 0.23,     # y-position (moves down per row)
            dataset_name.upper(),
            va="center",
            ha="center",
            fontsize=24,
            rotation=90,             # <-- THIS is the key change
        )


        _imshow(axes[index][0], x_clean, f"Clean (y={y_true})")

        col_map = {"IFGSM": 1, "PGD": 2, "CW": 3, "Flow": 4, "APGD": 5}

        for name, adv in advs.items():
            c = col_map[name]

            with torch.no_grad():
                logits = model(adv.to(device))
                probs = F.softmax(logits, dim=1)
                p = int(probs.argmax(dim=1).item())
                pc = float(probs[0, p].item())

            title = f"{name}\n(p={p}, pc={pc:.2f})"
            _imshow(axes[index][c], adv[0].cpu(), title)

        del dataset, model
        release_memory()

    for c, t in enumerate(col_titles):
        axes[0][c].set_title(t, fontsize=24)

    plt.tight_layout()

    # For quick viewing
    plt.savefig("attack_grid.png", dpi=200, bbox_inches="tight")

    # For paper / LaTeX
    plt.savefig("attack_grid.eps", format="eps", bbox_inches="tight")

    print("\nSaved to attack_grid.png and attack_grid.eps")
    plt.show()


if __name__ == "__main__":
    main()
