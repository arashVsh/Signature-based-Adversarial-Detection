import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from Constants import Models, Datasets, Attacks, PartitionNames
from Utils import (
    get_device,
    load_pretrained_model,
    load_original_dataset,
    load_healthy_confident_indices,
    load_confident_clean_samples,
    load_adversarial_samples,
    select_random_classes,
)
from Detection.ActivationExtractors import ActivationExtractor


# =========================================================
# Config
# =========================================================
BATCH_SIZE = 64
N_LAST_LAYERS = 5
MAX_SAMPLES_PER_CLASS = 200
CSV_PATH = "activation_shift_results.csv"


# =========================================================
# Metrics
# =========================================================
def compute_metrics(f_clean, f_adv):
    """
    Returns:
        rel_mean  : relative L2 shift (dimensionless, recommended)
        rel_std   : std of relative shift
        cos_mean  : cosine distance
    """
    diff = f_clean - f_adv

    l2 = torch.norm(diff, dim=1)
    clean_norm = torch.norm(f_clean, dim=1) + 1e-8

    # ✅ scale-invariant metric
    rel = l2 / clean_norm

    # optional geometric sanity metric
    cosine = 1 - torch.nn.functional.cosine_similarity(f_clean, f_adv)

    return (
        rel.mean().item(),
        rel.std().item(),
        cosine.mean().item(),
    )


# =========================================================
# Per-class analysis
# =========================================================
@torch.no_grad()
def analyze_class(model, extractor, clean_ds, adv_ds, device):
    clean_loader = DataLoader(clean_ds, batch_size=BATCH_SIZE, shuffle=False)
    adv_loader = DataLoader(adv_ds, batch_size=BATCH_SIZE, shuffle=False)

    all_clean, all_adv = [], []

    for (c, _), (a, _) in zip(clean_loader, adv_loader):

        c, a = c.to(device), a.to(device)

        # ---- clean ----
        extractor.reset()
        _ = model(c)
        feats_c = torch.cat([x.flatten(1) for x in extractor.activations], dim=1)

        # ---- adversarial ----
        extractor.reset()
        _ = model(a)
        feats_a = torch.cat([x.flatten(1) for x in extractor.activations], dim=1)

        all_clean.append(feats_c)
        all_adv.append(feats_a)

    f_clean = torch.cat(all_clean, dim=0)
    f_adv = torch.cat(all_adv, dim=0)

    return compute_metrics(f_clean, f_adv)


# =========================================================
# Main loop
# =========================================================
def main():

    device = get_device()

    attack_list = [
        Attacks.IFGSM,
        Attacks.PGD,
        Attacks.APGD,
        Attacks.CW,
        Attacks.FLOW_BASED,
    ]

    model_list = [
        Models.REP_VGG_A2,
        Models.RESNET18_CIFAR,
        Models.INCEPTION_V3,
        Models.RESNET18_SVHN,
        Models.WIDERESNET50_SVHN,
        Models.VIT,
    ]

    dataset_list = [
        Datasets.CIFAR_10,
        Datasets.CIFAR_100,
        Datasets.SVHN,
        Datasets.IMAGE_NET,
    ]

    rows = []

    for attack_name in attack_list:
        for model_name in model_list:
            for dataset_name in dataset_list:

                # -------------------------------------------------
                # compatibility rules
                # -------------------------------------------------
                if (
                    (
                        model_name in [Models.INCEPTION_V3, Models.VIT]
                        and dataset_name != Datasets.IMAGE_NET
                    )
                    or (
                        model_name == Models.RESNET18_CIFAR
                        and dataset_name != Datasets.CIFAR_10
                    )
                    or (
                        model_name in [Models.RESNET18_SVHN, Models.WIDERESNET50_SVHN]
                        and dataset_name != Datasets.SVHN
                    )
                    or (
                        model_name == Models.REP_VGG_A2
                        and dataset_name != Datasets.CIFAR_100
                    )
                ):
                    continue

                print(f"\n==============================")
                print(f"{attack_name} | {model_name} | {dataset_name}")
                print("==============================")

                model = load_pretrained_model(model_name, False, device).eval()
                extractor = ActivationExtractor(model, n_last_layers=N_LAST_LAYERS)

                dataset = load_original_dataset(dataset_name, model_name)
                confident_idx = load_healthy_confident_indices(model_name, dataset_name)

                classes = select_random_classes(dataset_name)

                rel_list = []
                cos_list = []

                # -------------------------------------------------
                # per class loop
                # -------------------------------------------------
                for cls in tqdm(classes, desc="Classes"):

                    clean_ds = load_confident_clean_samples(
                        target_class=cls,
                        original_dataset=dataset,
                        confident_clean_indices=confident_idx,
                        partition=PartitionNames.TEST,
                        model_name=model_name,
                        verbose=False,
                    )

                    adv_ds = load_adversarial_samples(
                        attack_name,
                        cls,
                        PartitionNames.TEST,
                        model_name,
                        dataset_name,
                        verbose=False,
                    )

                    rel_mean, rel_std, cos_mean = analyze_class(
                        model, extractor, clean_ds, adv_ds, device
                    )

                    rel_list.append(rel_mean)
                    cos_list.append(cos_mean)

                avg_rel = np.mean(rel_list)
                std_rel = np.std(rel_list)
                avg_cos = np.mean(cos_list)

                print(f"➡ Relative shift: {avg_rel:.4f} ± {std_rel:.4f}")

                rows.append(
                    {
                        "attack": attack_name,
                        "model": model_name,
                        "dataset": dataset_name,
                        "rel_shift_mean": avg_rel,
                        "rel_shift_std": std_rel,
                        "cosine_distance": avg_cos,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)

    print("\nSaved results to:", CSV_PATH)


# =========================================================
# Run
# =========================================================
if __name__ == "__main__":
    main()
