# attack.py

from Utils import (
    load_pretrained_model,
    load_original_dataset,
    select_random_classes,
    get_device,
    test_model_accuracy,
)
from Constants import PARTITIONS, Datasets
from MyAttacks.AttackManager import attack_manager
from collections import defaultdict
import torch


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--attack_name", type=str, required=True)
    args = parser.parse_args()

    MODEL_NAME = args.model_name
    DATASET_NAME = args.dataset_name
    ATTACK_NAME = args.attack_name

    device = get_device()
    max_iter = 80
    confidence_threshold = 0.7
    force_attack = False
    original_dataset = load_original_dataset(
        dataset_name=DATASET_NAME, model_name=MODEL_NAME
    )

    model = load_pretrained_model(
        model_name=MODEL_NAME,
        display_model_layers=False,
        device=device,
    )

    acc = test_model_accuracy(model, original_dataset, device, num_samples=1000)
    print("Final Evaluation Accuracy:", acc)

    target_classes: list[int] = select_random_classes(dataset_name=DATASET_NAME)

    if DATASET_NAME == Datasets.IMAGE_NET:
        class_to_indices = torch.load("class_to_indices.pt", weights_only=False)
        if not isinstance(class_to_indices, defaultdict):
            class_to_indices = defaultdict(list, class_to_indices)
    else:
        class_to_indices = None

    required_files: list[str] = [
        f"{partition}_adv.pt"
        for partition, n_required_samples in PARTITIONS.items()
        if n_required_samples > 0
    ]
    print(required_files)

    attack_manager(
        model=model,
        model_name=MODEL_NAME,
        attack_name=ATTACK_NAME,
        dataset_name=DATASET_NAME,
        original_dataset=original_dataset,
        device=device,
        target_classes=target_classes,
        class_to_indices=class_to_indices,  # pass None — manager will build mapping
        max_iter=max_iter,
        confidence_threshold=confidence_threshold,
        force_attack=force_attack,
        required_files=required_files,
    )


if __name__ == "__main__":
    main()
