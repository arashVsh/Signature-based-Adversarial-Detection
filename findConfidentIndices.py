import torch
import os
import random
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import defaultdict
from tqdm import tqdm
from math import ceil
from Constants import Models

from torchvision.datasets import CIFAR10, CIFAR100, SVHN
from Constants import Paths, Datasets
from Utils import (
    load_pretrained_model,
    get_device,
    get_n_classes,
    select_random_classes,
    safe_collate,
    SafeImageNet,
)


def find_confident_clean_indices(model_name, dataset_name):
    SEED = 42
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = get_device()

    # ------------------------------
    # Dataset-specific configuration
    # ------------------------------
    if dataset_name == Datasets.CIFAR_10:
        batch_size = 64
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
                ),
            ]
        )
        dataset = CIFAR10(
            Paths.get_original_dataset_path(dataset_name),
            train=True,
            transform=transform,
        )

    elif dataset_name == Datasets.CIFAR_100:
        batch_size = 64
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
                ),
            ]
        )
        dataset = CIFAR100(
            Paths.get_original_dataset_path(dataset_name),
            train=True,
            transform=transform,
        )

    elif dataset_name == Datasets.SVHN:
        batch_size = 64
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970]
                ),
            ]
        )
        dataset = SVHN(
            Paths.get_original_dataset_path(dataset_name),
            split="train",
            transform=transform,
            download=True,
        )

    elif dataset_name == Datasets.IMAGE_NET:
        batch_size = 32
        if model_name == Models.INCEPTION_V3:
            size = 299
        else:
            size = 224

        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        dataset = SafeImageNet(
            Paths.get_original_dataset_path(dataset_name),
            split="train",
            transform=transform,
        )
    else:
        raise ValueError(f"Unsupported dataset {dataset_name}")

    # ------------------------------
    # Model
    # ------------------------------
    model = load_pretrained_model(
        model_name=model_name, display_model_layers=False, device=device
    )
    model.eval()

    # ------------------------------
    # DataLoader
    # ------------------------------
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=safe_collate,
    )

    target_classes = set(select_random_classes(dataset_name))
    classwise_correct = defaultdict(list)

    # ------------------------------
    # Main scan
    # ------------------------------
    num_batches = ceil(len(dataset) / batch_size)
    global_offset = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in tqdm(
            enumerate(loader), total=num_batches, desc="🔍 Finding confident samples"
        ):
            if images.numel() == 0:
                continue

            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            confidences, preds = probs.max(dim=1)

            correct = preds.eq(labels)
            confident = confidences > 0.5
            target = torch.zeros_like(labels, dtype=torch.bool)
            for cls in target_classes:
                target |= labels.eq(cls)

            mask = correct & confident & target

            if not mask.any():
                global_offset += labels.size(0)
                continue

            batch_indices = torch.arange(
                global_offset, global_offset + labels.size(0), device=labels.device
            )

            selected_idx = batch_indices[mask].cpu().tolist()
            selected_cls = labels[mask].cpu().tolist()

            for i, c in zip(selected_idx, selected_cls):
                classwise_correct[c].append(i)

            global_offset += labels.size(0)

    # ------------------------------
    # Save results
    # ------------------------------
    n_classes, _ = get_n_classes(dataset_name)
    confident_indices = {c: classwise_correct[c] for c in range(n_classes)}

    save_path = Paths.get_confident_index_path(model_name, dataset_name)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(confident_indices, save_path)

    print(f"💾 Saved confident indices to {save_path}")
    return confident_indices



def main():
    model_list = [
        Models.REP_VGG_A2,
        Models.RESNET18_CIFAR,
        Models.INCEPTION_V3,
        Models.RESNET18_SVHN,
        Models.WIDERESNET50_SVHN,
        Models.VIT
    ]

    dataset_list = [
        Datasets.CIFAR_10,
        Datasets.CIFAR_100,
        Datasets.SVHN,
        Datasets.IMAGE_NET,
    ]

    for model_name in model_list:
        for dataset_name in dataset_list:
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

            find_confident_clean_indices(model_name=model_name, dataset_name=dataset_name)

    print("\nConfident indices were sucessfully created!")


# ---------- Main ----------
if __name__ == "__main__":
    main()