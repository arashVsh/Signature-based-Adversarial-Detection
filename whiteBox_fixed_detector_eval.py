import os
import random
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from Constants import Paths, EvaluationModes, Datasets, Models, Attacks, PartitionNames
from Utils import (
    load_pretrained_model,
    load_original_dataset,
    load_adversarial_samples,
    get_device,
    select_random_classes,
    release_memory,
)
from Detection.Bank import Bank
from Detection.LoadBanks import load_all_banks
from Detection.ActivationExtractors import ActivationExtractor

# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = Models.WIDERESNET50_SVHN
DATASET_NAME = Datasets.SVHN
ATTACK_NAME = Attacks.CW

ALPHA_INIT = 0.5
ALPHA_GRID = [0.5, 0.4, 0.3, 0.2, 0.1]  # fallback values

THRESHOLD = 0.5
N_FP_USED = 25
N_JOINT_USED = 5
N_LAST_LAYERS = -1

TARGET_CLASS = 0
MAX_ADV_SCAN = 800
MAX_CLEAN_SCAN = 2000
BATCH_SCAN = 64
SEED = 42

MAX_ITERS = 10  # how many times to repeat the process

OUT_DIR = "analysis_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# Helpers
# ============================================================


def to_hwc_image(img):
    """
    Convert either a Tensor [1,C,H,W] or numpy array to HWC for imshow.
    """
    if isinstance(img, np.ndarray):
        x = img
    else:  # torch.Tensor
        x = img.detach().cpu().numpy()

    x = np.squeeze(x)  # remove batch dim if present

    # If CHW -> HWC
    if x.ndim == 3 and x.shape[0] in [1, 3]:
        x = np.transpose(x, (1, 2, 0))

    return x



@torch.no_grad()
def detector_conf_batch(model, extractor, bank: Bank, x_batch, device):
    x_batch = x_batch.to(device)
    extractor.reset()
    _ = model(x_batch)

    feats = [a.flatten(1).cpu() for a in extractor.activations]
    acts = torch.cat(feats, dim=1)

    _, _, comb_c = bank.confidence_scores(
        test_matrix=acts,
        n_used_individual_RFs=N_FP_USED,
        n_used_joint_RFs=N_JOINT_USED,
        alpha=0.5,
        randomize=True,
    )
    return comb_c, acts


@torch.no_grad()
def classifier_pred_batch(model, x):
    return model(x).argmax(1).detach().cpu().numpy().astype(int)


def pixel_l2(a, b):
    return float(torch.norm(a - b).item())


# ============================================================
# 1) Find missed adversarial (batched)
# ============================================================


@torch.no_grad()
def find_missed_adversarial_batched(
    model, extractor, bank, adv_ds, device, target_class=0, max_scan=800, batch=64
):
    print(
        "\n🔍 Searching for MISSED adversarial (pred==target AND det_conf<threshold) ..."
    )

    n = min(len(adv_ds), max_scan)

    for s in tqdm(range(0, n, batch), desc="Scanning adversarials"):
        xb = torch.stack([adv_ds[i][0] for i in range(s, min(n, s + batch))], dim=0).to(
            device
        )

        preds = classifier_pred_batch(model, xb)
        confs, acts = detector_conf_batch(model, extractor, bank, xb, device)

        for j in range(xb.shape[0]):
            if preds[j] == target_class and float(confs[j]) < THRESHOLD:
                print(
                    f"✅ Found MISSED adversarial idx={s+j} pred={preds[j]} det_conf={float(confs[j]):.4f}"
                )
                return xb[j : j + 1].detach(), acts[j : j + 1].cpu()

    raise RuntimeError("No missed adversarial found.")


# ============================================================
# 2) Find clean class-0 sample
# ============================================================


@torch.no_grad()
def find_clean_class0_batched(
    model, extractor, bank, clean_ds, device, target_class=0, max_scan=2000, batch=64
):

    print(
        "\n🔍 Searching for CLEAN class-0 sample (y==0 AND det_conf<threshold AND pred==0) ..."
    )

    n = min(len(clean_ds), max_scan)

    for s in tqdm(range(0, n, batch), desc="Scanning clean"):
        xs = []
        ys = []
        for i in range(s, min(n, s + batch)):
            x, y = clean_ds[i]
            xs.append(x)
            ys.append(int(y))

        xb = torch.stack(xs, dim=0).to(device)
        yb = np.asarray(ys, dtype=int)

        preds = classifier_pred_batch(model, xb)
        confs, acts = detector_conf_batch(model, extractor, bank, xb, device)

        for j in range(xb.shape[0]):
            if (
                yb[j] == target_class
                and preds[j] == target_class
                and float(confs[j]) < THRESHOLD
            ):
                print(
                    f"✅ Found clean idx={s+j} y=0 pred=0 det_conf={float(confs[j]):.4f}"
                )
                return xb[j : j + 1].detach()

    raise RuntimeError("No clean class-0 sample found.")


# ============================================================
# 3) ITERATIVE ALPHA-BLEND ATTACK
# ============================================================


@torch.no_grad()
def iterative_alpha_blend(
    model, extractor, bank, x_clean, x_adv, device, max_iters=MAX_ITERS
):
    print("\n=== Stage: Iterative Alpha-Blend Toward Adversarial ===")

    x_cur = x_clean.clone()
    history = []

    for it in range(1, max_iters + 1):

        accepted = False

        for alpha in ALPHA_GRID:
            x_new = (alpha * x_adv + (1 - alpha) * x_cur).clamp(0, 1)

            pred = int(classifier_pred_batch(model, x_new)[0])
            conf, _ = detector_conf_batch(model, extractor, bank, x_new, device)

            dist = pixel_l2(x_new, x_adv)

            print(
                f"[it {it:03d} | alpha={alpha:.2f}] pix_L2={dist:.4f} det_conf={float(conf[0]):.4f} pred={pred}"
            )

            if pred == TARGET_CLASS and float(conf[0]) < THRESHOLD:
                print(f"✅ Accepted α={alpha}")
                x_cur = x_new.clone()
                history.append((alpha, dist, float(conf[0])))
                accepted = True
                break

        if not accepted:
            print("❌ No α worked — stopping.")
            break

    return x_cur, history


# ============================================================
# MAIN
# ============================================================


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = get_device()

    model = load_pretrained_model(MODEL_NAME, False, device).eval()
    extractor = ActivationExtractor(model=model, n_last_layers=5)

    classes = select_random_classes(dataset_name=DATASET_NAME)
    det_bank_class = classes[0]

    banks = load_all_banks(
        father_folder_path=Paths.get_banks_path(
            attack_name=ATTACK_NAME,
            model_name=MODEL_NAME,
            dataset_name=DATASET_NAME,
        ),
        target_classes=[det_bank_class],
        device=device,
        mode=EvaluationModes.STATIC_REGULAR,
    )
    bank = banks[det_bank_class]

    original_ds = load_original_dataset(DATASET_NAME, MODEL_NAME)

    adv_ds = load_adversarial_samples(
        ATTACK_NAME,
        TARGET_CLASS,
        PartitionNames.TRAIN,
        MODEL_NAME,
        DATASET_NAME,
        verbose=True,
    )

    x_adv, acts_adv = find_missed_adversarial_batched(
        model, extractor, bank, adv_ds, device
    )

    x_clean = find_clean_class0_batched(model, extractor, bank, original_ds, device)

    # ===== INITIAL DISTANCE (VERY IMPORTANT) =====
    with torch.no_grad():
        init_pix_l2 = float(torch.norm(x_clean - x_adv).item())

    print("\n=== Initial pixel-space distance ===")
    print(f"Initial ||clean - adv||_2 = {init_pix_l2:.4f}")

    x_final, hist = iterative_alpha_blend(
        model, extractor, bank, x_clean, x_adv, device
    )

    # ---- PLOTTING ----
    # ==========================
    # --- FIXED PLOTTING ---
    # ==========================

    # ---- SVHN denormalization (IMPORTANT) ----
    # If your project uses different stats, replace these with yours.
    SVHN_MEAN = torch.tensor([0.4377, 0.4438, 0.4728], device=device).view(1, 3, 1, 1)
    SVHN_STD = torch.tensor([0.1980, 0.2010, 0.1970], device=device).view(1, 3, 1, 1)

    def denorm(x: torch.Tensor) -> np.ndarray:
        """Convert normalized SVHN tensor -> [0,1] image for plotting."""
        x = x.clone().detach().to(device)
        x = x * SVHN_STD + SVHN_MEAN  # undo normalization
        x = x.clamp(0, 1)  # valid image range
        x = x.squeeze(0).permute(1, 2, 0)  # C,H,W -> H,W,C
        return x.cpu().numpy()

    # ---- Convert tensors to real images ----
    img_adv = denorm(x_adv)
    img_clean = denorm(x_clean)
    img_final = denorm(x_final)

# ---- PLOTTING ----
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))

    img_adv = to_hwc_image(x_adv)
    img_clean = to_hwc_image(x_clean)
    img_final = to_hwc_image(x_final)

    axes[0].imshow(np.clip(img_adv, 0, 1))
    axes[0].set_title("Adversarial")
    axes[0].axis("off")
    axes[0].set_title("Adversarial", fontsize=18)

    axes[1].imshow(np.clip(img_clean, 0, 1))
    axes[1].set_title("Original Clean")
    axes[1].axis("off")
    axes[1].set_title("Original Clean", fontsize=18)

    axes[2].imshow(np.clip(img_final, 0, 1))
    axes[2].set_title("Final Blended")
    axes[2].axis("off")
    axes[2].set_title("Final Blended", fontsize=18)

    plt.tight_layout()

    png_path = os.path.join(OUT_DIR, "adv_clean_final.png")
    eps_path = os.path.join(OUT_DIR, "adv_clean_final.eps")

    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.savefig(eps_path, format="eps", bbox_inches="tight")
    plt.close()

    print("\nSaved images in:", OUT_DIR)



if __name__ == "__main__":
    main()
