#!/usr/bin/env python
import os
import pickle
import random
import numpy as np
import torch
import torch.nn as nn

from Constants import Models, Datasets, Attacks, Paths
from Detection.Bank import Bank
from Utils import select_random_classes, get_device


# ------------------------------------------------------------------
# 1) Determine N (last layers) per your rule
# ------------------------------------------------------------------
def get_n_last_layers(model_name: str) -> int:
    if model_name in [Models.RESNET18_SVHN, Models.WIDERESNET50_SVHN]:
        return 5
    else:
        return 8


# ------------------------------------------------------------------
# 2) Compute total neurons in last N layers
# ------------------------------------------------------------------
def count_neurons_in_last_n_layers(model: nn.Module, n_last_layers: int, input_size: int):
    """
    Runs a dummy forward pass and captures the output dimensions
    of the last N layers that produce activations.
    Returns the total number of scalar neurons in those layers.
    """
    model.eval()

    activations = []
    handles = []

    def hook_fn(module, inp, out):
        if isinstance(out, torch.Tensor):
            activations.append(out)

    # Register hooks on all modules
    modules = list(model.modules())[1:]  # skip root
    for m in modules:
        handles.append(m.register_forward_hook(hook_fn))

    # Dummy input
    dummy = torch.randn(1, 3, input_size, input_size)

    with torch.no_grad():
        _ = model(dummy)

    # Remove hooks
    for h in handles:
        h.remove()

    # Take last N activation-producing layers
    last_acts = activations[-n_last_layers:]

    total_neurons = 0
    for act in last_acts:
        total_neurons += act.numel() // act.shape[0]  # per-sample neurons

    return total_neurons


# ------------------------------------------------------------------
# 3) Load MI dictionary (unchanged)
# ------------------------------------------------------------------
def load_mi_dict(model_name: str, dataset_name: str, attack_name: str):
    mi_folder = Paths.get_mi_folder(
        dataset_name=dataset_name,
        attack_name=attack_name,
        model_name=model_name,
    )

    files = [f for f in os.listdir(mi_folder) if f.endswith(".pkl")]
    assert len(files) > 0, f"No MI file found in {mi_folder}"

    mi_path = os.path.join(mi_folder, files[0])
    with open(mi_path, "rb") as f:
        mi_data = pickle.load(f)

    mi_scores = np.asarray(mi_data["mi_scores"], dtype=np.float32)
    mi_neuron_ids = mi_data["neuron_ids"]

    mi_dict = {}
    for nid, s in zip(mi_neuron_ids, mi_scores):
        try:
            idx = int(str(nid).split("_")[-1])
            mi_dict[idx] = float(s)
        except Exception:
            continue

    return mi_dict


# ------------------------------------------------------------------
# 4) Analyze one bank (updated)
# ------------------------------------------------------------------
def analyze_bank_for_class(
    model_name: str,
    dataset_name: str,
    attack_name: str,
    target_class: int,
):
    device = get_device()

    bank_dir = Paths.get_banks_path(
        model_name=model_name,
        dataset_name=dataset_name,
        attack_name=attack_name,
    )

    class_bank_path = os.path.join(bank_dir, f"class_{target_class}", "static")
    print(f"\n📦 Loading Bank: {class_bank_path}")
    assert os.path.isdir(class_bank_path), f"Bank not found: {class_bank_path}"

    # Load bank
    bank = Bank(device=torch.device("cpu"))
    bank.load(class_bank_path)

    # Basic bank stats
    num_sigs = len(bank.signatures)
    fp_size = len(bank.signatures[0].indices) if num_sigs > 0 else 0
    total_neurons_bank = num_sigs * fp_size  # with duplicates

    all_neurons = []
    for fp in bank.signatures:
        all_neurons.extend(fp.indices)
    unique_neurons = len(set(all_neurons))

    # Load model to count neurons in last N layers
    from Utils import load_pretrained_model

    model = load_pretrained_model(model_name, False, device)

    # Determine input size
    if dataset_name in [Datasets.CIFAR_10, Datasets.CIFAR_100, Datasets.SVHN]:
        input_size = 32
    else:
        input_size = 299 if model_name == Models.INCEPTION_V3 else 224

    n_last_layers = get_n_last_layers(model_name)
    total_neurons_last_layers = count_neurons_in_last_n_layers(
        model, n_last_layers, input_size
    )

    print(f"🔹 # Last layers used (N): {n_last_layers}")
    print(f"🔹 Total neurons in last {n_last_layers} layers: {total_neurons_last_layers}")
    print(f"🔹 Total neurons in bank (with duplicates): {total_neurons_bank}")
    print(f"🔹 Unique neurons in bank (without duplicates): {unique_neurons}")

    return {
        "model": model_name,
        "dataset": dataset_name,
        "n_last_layers": n_last_layers,
        "total_neurons_last_layers": total_neurons_last_layers,
        "total_neurons_bank": total_neurons_bank,
        "unique_neurons_bank": unique_neurons,
    }


# ------------------------------------------------------------------
# 5) Main loop (set attack here)
# ------------------------------------------------------------------
def main():
    attack_list = [
        Attacks.PGD,   # <-- CHANGE HERE if PGD missing
    ]

    model_list = [
        Models.VIT,
        Models.INCEPTION_V3,
        Models.RESNET18_CIFAR,
        Models.RESNET18_SVHN,
        Models.WIDERESNET50_SVHN,
        Models.REP_VGG_A2,
    ]

    dataset_map = {
        Models.VIT: Datasets.IMAGE_NET,
        Models.INCEPTION_V3: Datasets.IMAGE_NET,
        Models.RESNET18_CIFAR: Datasets.CIFAR_10,
        Models.RESNET18_SVHN: Datasets.SVHN,
        Models.WIDERESNET50_SVHN: Datasets.SVHN,
        Models.REP_VGG_A2: Datasets.CIFAR_100,
    }

    results = {}

    for attack in attack_list:
        for model in model_list:
            dataset = dataset_map[model]

            print("\n" + "=" * 80)
            print(f"🔍 ANALYZING: {model.upper()} | {dataset.upper()} | {attack.upper()}")
            print("=" * 80)

            selected_classes = select_random_classes(dataset, display_selected_classes=False)
            target_class = selected_classes[0]

            print(f"🎯 Using target class: {target_class}")

            try:
                stats = analyze_bank_for_class(
                    model_name=model,
                    dataset_name=dataset,
                    attack_name=attack,
                    target_class=target_class,
                )
                results[(model, dataset, attack)] = stats
            except Exception as e:
                print(f"❌ Failed for {model}-{dataset}-{attack}: {e}")

    print("\n✅ DONE. Final structured results:")
    for k, v in results.items():
        print(k, "→", v)


if __name__ == "__main__":
    main()
