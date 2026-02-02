#!/usr/bin/env python
import os
import pickle
import numpy as np
import torch
import torch.nn as nn

from Constants import Models, Datasets, Attacks, Paths
from Utils import (
    select_random_classes,
    load_pretrained_model,
    get_device,
)
from Detection.Bank import Bank


def get_n_last_layers(model_name: str) -> int:
    if model_name in [Models.RESNET18_SVHN, Models.WIDERESNET50_SVHN]:
        return 5
    else:
        return 8


def count_neurons_in_last_n_layers(model: nn.Module, n_last_layers: int, input_size: int):
    model.eval()

    device = next(model.parameters()).device

    activations = []
    handles = []

    def hook_fn(module, inp, out):
        if isinstance(out, torch.Tensor):
            activations.append(out)

    for m in model.modules():
        handles.append(m.register_forward_hook(hook_fn))

    dummy = torch.randn(1, 3, input_size, input_size, device=device)

    with torch.no_grad():
        _ = model(dummy)

    for h in handles:
        h.remove()

    last_acts = activations[-n_last_layers:]

    total = 0
    for act in last_acts:
        total += act.numel() // act.shape[0]

    return total


def load_mi_dict(model_name: str, dataset_name: str, attack_name: str):
    mi_folder = Paths.get_mi_folder(
        dataset_name=dataset_name,
        attack_name=attack_name,
        model_name=model_name,
    )

    files = [f for f in os.listdir(mi_folder) if f.endswith(".pkl")]
    assert len(files) > 0, f"No MI file found in {mi_folder}"

    with open(os.path.join(mi_folder, files[0]), "rb") as f:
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

    bank = Bank(device=torch.device("cpu"))
    bank.load(class_bank_path)

    all_neurons = []
    for fp in bank.signatures:
        all_neurons.extend(fp.indices)
    unique_neurons = len(set(all_neurons))

    model = load_pretrained_model(model_name, False, device)

    if dataset_name in [Datasets.CIFAR_10, Datasets.CIFAR_100, Datasets.SVHN]:
        input_size = 32
    else:
        input_size = 299 if model_name == Models.INCEPTION_V3 else 224

    n_last_layers = get_n_last_layers(model_name)
    total_last_layer_neurons = count_neurons_in_last_n_layers(
        model, n_last_layers, input_size
    )

    mi_dict = load_mi_dict(model_name, dataset_name, attack_name)
    fp_mi_scores = [fp.mi_score(mi_dict) for fp in bank.signatures]

    return {
        "model": model_name,
        "dataset": dataset_name,
        "N_last_layers": n_last_layers,
        "neurons_last_layers": total_last_layer_neurons,
        "unique_neurons_bank": unique_neurons,
        "mi_min": float(np.min(fp_mi_scores)),
        "mi_max": float(np.max(fp_mi_scores)),
        "mi_mean": float(np.mean(fp_mi_scores)),
    }


def main():
    attack_list = [Attacks.PGD]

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

            selected_classes = select_random_classes(
                dataset, display_selected_classes=False
            )
            target_class = selected_classes[0]

            stats = analyze_bank_for_class(
                model_name=model,
                dataset_name=dataset,
                attack_name=attack,
                target_class=target_class,
            )

            results[(model, dataset, attack)] = stats

    print("\nFINAL RESULTS (copy-paste this):")
    for k, v in results.items():
        print(k, "→", v)


if __name__ == "__main__":
    main()
