import pickle
from tqdm import tqdm
from Detection.ActivationExtractors import ActivationExtractor
import torch
import numpy as np
from CustomDataset import MyCustomDataset
from Constants import Paths
import os
from Utils import folder_and_files_exist
import matplotlib.pyplot as plt

def plot_variance_vs_mi(variances_filtered, mi_scores, target_class):
    plt.figure(figsize=(6, 4))
    plt.scatter(variances_filtered, mi_scores, alpha=0.3, s=3)
    plt.title(f"Neuron Variance vs MI (Class {target_class})")
    plt.xlabel("Variance")
    plt.ylabel("Mutual Information")
    plt.xscale("log")
    plt.yscale("log")
    plt.tight_layout()
    plt.close()

def plot_mi_distribution(mi_scores, variance_threshold, target_class):
    plt.figure(figsize=(8, 4))
    plt.hist(mi_scores, bins=100, log=True)
    plt.title(f"Neuron MI Distribution (Class {target_class})\nVariance Threshold: {variance_threshold}")
    plt.xlabel("Mutual Information (nats)")
    plt.ylabel("Count (log scale)")
    plt.tight_layout()
    plt.close()

import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.feature_selection import mutual_info_classif
from tqdm import tqdm
import contextlib
import functools


def calculate_modelwide_neuron_mi(
    model,
    model_name: str,
    dataset_name: str,
    attack_name: str,
    clean_dataset: MyCustomDataset,
    adv_dataset: MyCustomDataset,
    device: torch.device,
    n_last_layers: int,
    batch_size: int,
    target_class: int,
    force_mi_calculation: bool = False,
) -> None:
    mi_folder = Paths.get_mi_folder(
        model_name=model_name,
        dataset_name=dataset_name,
        attack_name=attack_name,
    )
    os.makedirs(mi_folder, exist_ok=True)
    save_filename = f"{target_class}.pkl"
    mi_file_path = os.path.join(mi_folder, save_filename)
    
    if (not force_mi_calculation) and folder_and_files_exist(mi_folder, [save_filename]):
        print(f"⚠️ MI file for class {target_class} already exists at {mi_file_path}. Skipping execution.")
        return

    VARIANCE_THRESHOLD = 0.1  # <--- manually adjustable
    MI_SAMPLING_RATIO = 0.2
    MI_MIN_SAMPLES = 2000
    MI_N_NEIGHBORS = 3
    MI_PLACEHOLDER = 0.0  # MI for below-threshold neurons
    model.eval()
    extractor = ActivationExtractor(model, n_last_layers=n_last_layers)
    
    if device.type == "cuda":
        autocast_ctx = functools.partial(torch.amp.autocast, "cuda")
    else:
        autocast_ctx = contextlib.nullcontext

    try:
        # === Dummy forward pass to determine neuron count ===
        dummy_loader = DataLoader(clean_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        dummy_imgs, _ = next(iter(dummy_loader))
        dummy_imgs = dummy_imgs.to(device, non_blocking=True)
        extractor.reset()
        
        with torch.no_grad():
            with autocast_ctx():
                _ = model(dummy_imgs)
        
        dummy_batch_acts = [act.flatten(start_dim=1).cpu().numpy() for act in extractor.activations]
        dummy_combined = np.concatenate(dummy_batch_acts, axis=1)
        total_neurons = dummy_combined.shape[1]
        print(f"🔧 Detected {total_neurons} neurons in last {n_last_layers} layers.")
        
        neuron_ids = np.array([f"neuron_{i}" for i in range(total_neurons)])
        num_clean = len(clean_dataset)
        num_adv = len(adv_dataset)
        total_samples = num_clean + num_adv
        print(f"📊 Allocating activation matrix for {total_samples} samples.")
        
        all_activations = np.empty((total_samples, total_neurons), dtype=np.float32)
        all_labels = np.empty(total_samples, dtype=np.int32)
        write_index = 0

        def process_loader(loader, label_value, desc):
            nonlocal write_index, all_activations, total_neurons

            for imgs, _ in tqdm(loader, desc=desc):
                imgs = imgs.to(device, non_blocking=True)
                extractor.reset()

                with torch.no_grad():
                    with autocast_ctx():
                        _ = model(imgs)

                batch_acts = [act.flatten(start_dim=1).cpu().numpy() for act in extractor.activations]
                combined = np.concatenate(batch_acts, axis=1)
                bsz, feat_dim = combined.shape

                # 🛡️ SAFETY FALLBACK — only triggers for SVHN-ResNet18 mismatch
                if feat_dim != total_neurons:
                    print("⚠️ Activation size mismatch detected. Adjusting allocation safely.")
                    new_all = np.empty((all_activations.shape[0], feat_dim), dtype=np.float32)
                    new_all[:, :min(total_neurons, feat_dim)] = all_activations[:, :min(total_neurons, feat_dim)]
                    all_activations = new_all
                    total_neurons = feat_dim

                all_activations[write_index:write_index + bsz] = combined
                all_labels[write_index:write_index + bsz] = label_value
                write_index += bsz


        loader_clean = DataLoader(clean_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        loader_adv = DataLoader(adv_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

        print("🔍 Extracting clean activations...")
        process_loader(loader_clean, 0, "Clean")
        print("🔍 Extracting adversarial activations...")
        process_loader(loader_adv, 1, "Adversarial")
        print("✅ Activation extraction complete.")

        # === Variance filtering ===
        variances = all_activations.var(axis=0)
        keep_mask = variances >= VARIANCE_THRESHOLD
        drop_mask = ~keep_mask
        print(f"📉 Kept {keep_mask.sum()} / {total_neurons} neurons (variance ≥ {VARIANCE_THRESHOLD})")
        print(f"🪫 Dropped {drop_mask.sum()} neurons (placeholder MI assigned)")
        filtered_activations = all_activations[:, keep_mask]
        X = filtered_activations
        y = all_labels
        n_samples = X.shape[0]

        if MI_SAMPLING_RATIO < 1.0 and n_samples > MI_MIN_SAMPLES:
            idx_clean = np.where(y == 0)[0]
            idx_adv = np.where(y == 1)[0]
            clean_sub = np.random.choice(idx_clean, size=int(len(idx_clean) * MI_SAMPLING_RATIO), replace=False)
            adv_sub = np.random.choice(idx_adv, size=int(len(idx_adv) * MI_SAMPLING_RATIO), replace=False)
            subset_idx = np.concatenate([clean_sub, adv_sub])
            X_mi = X[subset_idx]
            y_mi = y[subset_idx]
            print(f"🧪 MI subsample: {len(subset_idx)} / {n_samples}")
        else:
            X_mi, y_mi = X, y
            print("🧪 MI full dataset mode")

        # === Compute MI only for kept neurons ===
        print("⚙️ Computing Mutual Information (This may take a while) ...")
        mi_kept = mutual_info_classif(
            X_mi, y_mi, discrete_features=False, n_neighbors=MI_N_NEIGHBORS, random_state=0,
        )

        # === Build full MI array including dropped neurons ===
        mi_scores_full = np.full(total_neurons, MI_PLACEHOLDER, dtype=np.float32)
        mi_scores_full[keep_mask] = mi_kept

        # === Ensure save block remains unchanged ===
        mi_scores = mi_scores_full
        filtered_neuron_ids = neuron_ids  # full neuron list

        # === SAVE without changing original block ===
        mi_results = {
            "target_class": target_class,
            "num_neurons": len(mi_scores),
            "mi_scores": mi_scores.tolist(),
            "neuron_ids": filtered_neuron_ids.tolist(),
        }
        
        with open(mi_file_path, "wb") as f:
            pickle.dump(mi_results, f)
        print(f"🎉 Saved MI results to {mi_file_path}")
    
    finally:
        extractor.remove_hooks()
        del extractor
