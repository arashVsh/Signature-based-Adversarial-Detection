import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import os
import random
import torch
import gc
import torchvision
from torchvision import transforms
import torch.nn as nn
from itertools import chain
from Constants import Models, Paths, PartitionNames, Datasets
from CustomDataset import MyCustomDataset
import torchvision.datasets as datasets
from Constants import PARTITIONS
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
import timm
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.utils.data.dataloader import default_collate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

class AugmentationStrengthController:
    """
    Reliable, explicit controller for augmentation strength.
    """

    def __init__(
        self,
        start: float = 0.0,
        step: float = 0.02,
        max_strength: float = 1.0,
    ):
        self.strength = start
        self.step = step
        self.max_strength = max_strength

    def advance(self) -> float:
        """Advance and return current strength."""
        self.strength = min(self.max_strength, self.strength + self.step)
        return self.strength

    def get(self) -> float:
        return self.strength

    def reset(self):
        self.strength = 0.0


@torch.no_grad()
def augment_until_prediction_preserved(
    model,
    img: torch.Tensor,
    target_class: int,
    aug_ctrl: AugmentationStrengthController,
    device: torch.device,
    max_attempts: int = 10,
):
    model.eval()

    # Advance ONCE per image
    base_strength = aug_ctrl.advance()

    for attempt in range(max_attempts):
        strength = base_strength * (attempt + 1) / max_attempts

        aug = augment_tensor(img, strength)

        logits = model(aug.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1).item()

        if pred == target_class:
            return aug

    return img


def augment_tensor(img: torch.Tensor, strength: float) -> torch.Tensor:
    x = img.clone()

    # -------------------------
    # Color jitter
    # -------------------------
    if random.random() < 0.8:
        s = 0.15 * strength
        x = TF.adjust_brightness(x, 1.0 + random.uniform(-s, s))
        x = TF.adjust_contrast(x, 1.0 + random.uniform(-s, s))
        x = TF.adjust_saturation(x, 1.0 + random.uniform(-s, s))
        x = TF.adjust_hue(x, random.uniform(-0.02 * strength, 0.02 * strength))

    # -------------------------
    # Gaussian noise
    # -------------------------
    if random.random() < 0.5:
        sigma = random.uniform(0.002, 0.02 * strength)
        x = x + torch.randn_like(x) * sigma

    # -------------------------
    # Salt & pepper
    # -------------------------
    if random.random() < 0.3:
        h, w = x.shape[-2:]
        prob = 0.0005 + 0.002 * strength
        mask = torch.rand(h, w, device=x.device) < prob
        x[:, mask] = torch.rand((), device=x.device)

    # -------------------------
    # JPEG-style downscale
    # -------------------------
    if random.random() < 0.5:
        h, w = x.shape[-2:]
        min_ratio = 1.0 - 0.4 * strength
        ratio = random.uniform(min_ratio, 1.0)
        h2, w2 = max(1, int(h * ratio)), max(1, int(w * ratio))
        y = torch.nn.functional.interpolate(
            x.unsqueeze(0), size=(h2, w2), mode="bilinear", align_corners=False
        )
        x = torch.nn.functional.interpolate(
            y, size=(h, w), mode="bilinear", align_corners=False
        ).squeeze(0)

    # -------------------------
    # Blur
    # -------------------------
    if random.random() < 0.3:
        k = 3 if strength < 0.5 else random.choice([3, 5])
        x = TF.gaussian_blur(x, kernel_size=k)

    # -------------------------
    # Unsharp mask
    # -------------------------
    if random.random() < 0.3:
        blurred = TF.gaussian_blur(x, kernel_size=5)
        x = x + (x - blurred) * random.uniform(0.05, 0.4 * strength)

    # -------------------------
    # Patch dropout
    # -------------------------
    if random.random() < 0.4:
        h, w = x.shape[-2:]
        ratio = random.uniform(0.02, 0.2 * strength)
        ph, pw = max(1, int(h * ratio)), max(1, int(w * ratio))
        top = random.randint(0, h - ph)
        left = random.randint(0, w - pw)
        x[:, top : top + ph, left : left + pw] = 0.0

    # -------------------------
    # Channel dropout
    # -------------------------
    if random.random() < 0.1 * strength:
        c = random.randint(0, 2)
        x[c] = 0.0

    return x.clamp(0.0, 1.0)


def get_device(show_device_info=False) -> torch.device:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🧠 Using device: {device}")
    if show_device_info:
        print(f"🧠 Available CPU cores: {os.cpu_count()}")
        num_gpus = torch.cuda.device_count()
        print(f"🖥️ Number of GPUs available: {num_gpus}")
        for i in range(num_gpus):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    return torch.device(device)


def load_pretrained_model(
    model_name: str,
    display_model_layers: bool,
    device: torch.device,
) -> nn.Module:

    Models.validate(model_name=model_name)

    # -------------------------------------------
    # CIFAR MODELS
    # -------------------------------------------

    if model_name == Models.REP_VGG_A2:
        print("Loading RepVGG-A2 pretrained on CIFAR-100...")
        model = torch.hub.load(
            "chenyaofo/pytorch-cifar-models",
            "cifar100_repvgg_a2",
            pretrained=True,
        )
    elif model_name == Models.RESNET18_SVHN:
        ckpt_path = "../A_FP_Data_2/CIFAR_Data/checkpoints/resnet18_svhn.pth"
        os.makedirs("../A_FP_Data_2/CIFAR_Data/checkpoints", exist_ok=True)

        def build_resnet18_svhn():
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            model.fc = nn.Linear(model.fc.in_features, 10)
            return model.to(device)

        def finetune_svhn(model, epochs=15):
            transform_train = transforms.Compose(
                [
                    transforms.RandomCrop(32, padding=4),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        [0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970]
                    ),
                ]
            )

            trainset = datasets.SVHN(
                "./data", split="train", transform=transform_train, download=True
            )
            loader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4)

            opt = optim.SGD(
                model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
            )
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            loss_fn = nn.CrossEntropyLoss()

            for e in range(epochs):
                model.train()
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    loss = loss_fn(model(x), y)
                    loss.backward()
                    opt.step()
                sched.step()
                print(f"Epoch {e+1}/{epochs} done")

            torch.save(model.state_dict(), ckpt_path)

        model = build_resnet18_svhn()
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        else:
            finetune_svhn(model)


    elif model_name == Models.WIDERESNET50_SVHN:
        ckpt_path = "../A_FP_Data_2/CIFAR_Data/checkpoints/wideresnet_svhn.pth"
        os.makedirs("../A_FP_Data_2/CIFAR_Data/checkpoints", exist_ok=True)

        def build_wrn_svhn():
            model = timm.create_model(
                "wide_resnet50_2.tv_in1k",
                pretrained=True,
                num_classes=10,
            )
            model = model.to(device=device)
            model.eval()
            return model

        def finetune_wrn(model, epochs=15):
            transform_train = transforms.Compose(
                [
                    transforms.RandomCrop(32, padding=4),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        [0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970]
                    ),
                ]
            )

            trainset = datasets.SVHN(
                "./data", split="train", transform=transform_train, download=True
            )
            loader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4)

            opt = optim.SGD(
                model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
            )
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            loss_fn = nn.CrossEntropyLoss()

            for e in range(epochs):
                model.train()
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    loss = loss_fn(model(x), y)
                    loss.backward()
                    opt.step()
                sched.step()
                print(f"Epoch {e+1}/{epochs} done")

            torch.save(model.state_dict(), ckpt_path)

        model = build_wrn_svhn()
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        else:
            finetune_wrn(model)

    elif model_name == Models.RESNET18_CIFAR:
        ckpt_path = "../A_FP_Data_2/CIFAR_Data/checkpoints/resnet18_cifar10.pth"
        os.makedirs("../A_FP_Data_2/CIFAR_Data/checkpoints", exist_ok=True)

        # ----- Construct ResNet18 -----
        def build_resnet18_cifar10():
            model = torchvision.models.resnet18(pretrained=True)
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            model.fc = nn.Linear(model.fc.in_features, 10)
            return model.to(device)

        # ----- Training utility -----
        def finetune_resnet18(model, epochs=15):
            # CIFAR10 loaders
            transform_train = transforms.Compose(
                [
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
                    ),
                ]
            )

            trainset = torchvision.datasets.CIFAR10(
                root="./data", train=True, download=True, transform=transform_train
            )
            trainloader = DataLoader(
                trainset, batch_size=128, shuffle=True, num_workers=4
            )

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.SGD(
                model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

            for epoch in range(epochs):
                model.train()
                correct, total = 0, 0

                for imgs, labels in trainloader:
                    imgs, labels = imgs.to(device), labels.to(device)

                    optimizer.zero_grad()
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()

                scheduler.step()
                print(f"Epoch [{epoch+1}/{epochs}] Acc: {100 * correct / total:.2f}%")

            torch.save(model.state_dict(), ckpt_path)
            print(f"💾 Saved fine-tuned checkpoint: {ckpt_path}")

        # ----- Load or Fine-Tune -----
        if os.path.exists(ckpt_path):
            print(f"📂 Loading local CIFAR-10 checkpoint: {ckpt_path}")
            model = build_resnet18_cifar10()
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        else:
            print(
                "❗ No CIFAR-10 checkpoint found — Fine-tuning from ImageNet ResNet18..."
            )
            model = build_resnet18_cifar10()
            finetune_resnet18(model, epochs=15)

        print("🚀 ResNet18 CIFAR-10 ready!")

    # -------------------------------------------
    # IMAGENET MODELS
    # -------------------------------------------
    elif model_name == Models.INCEPTION_V3:
        model = timm.create_model("inception_v3", pretrained=True)
    elif model_name == Models.VIT:
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)


    if display_model_layers:
        for name, module in model.named_modules():
            print(name)

    model = model.to(device=device)
    model.eval()
    print(f"Loaded pre-trained {model_name}.")
    return model


def test_model_accuracy(model, dataset, device, num_samples=1000, batch_size=32):
    from torch.utils.data import Subset, DataLoader

    subset_indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    subset = Subset(dataset, subset_indices)

    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4)

    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    acc = correct / total
    print(f"📊 Accuracy on {total} random samples: {acc:.4f}")
    return acc


def load_original_dataset(dataset_name: str, model_name: str):
    Datasets.validate(dataset_name=dataset_name)
    Models.validate(model_name=model_name)

    dataset_path = Paths.get_original_dataset_path(dataset_name=dataset_name)
    print(f"📥 Loading {dataset_name} dataset from {dataset_path}")

    # ------------------------------ Mean / Std by dataset -----------------------------
    if dataset_name == Datasets.CIFAR_10:
        mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
        input_size = 32
    elif dataset_name == Datasets.CIFAR_100:
        mean, std = [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
        input_size = 32
    elif dataset_name == Datasets.SVHN:
        mean, std = [0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970]  # 🔹 SVHN stats
        input_size = 32
    else:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        if model_name == Models.INCEPTION_V3:
            input_size = 299
        elif model_name == Models.VIT:
            input_size = 224

    # ------------------------------ Transform ----------------------------------------
    if dataset_name in [Datasets.CIFAR_10, Datasets.CIFAR_100, Datasets.SVHN]:
        # Keep native 32×32 resolution
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    elif dataset_name == Datasets.IMAGE_NET:
        transform = transforms.Compose(
            [
                transforms.Resize(input_size),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    # ------------------------------ Load dataset -------------------------------------
    match dataset_name:
        case Datasets.CIFAR_10:
            original_dataset = datasets.CIFAR10(
                root=dataset_path, train=True, transform=transform, download=True
            )
        case Datasets.CIFAR_100:
            original_dataset = datasets.CIFAR100(
                root=dataset_path, train=True, transform=transform, download=True
            )
        case Datasets.SVHN:  # 🔹 NEW
            original_dataset = datasets.SVHN(
                root=dataset_path, split="train", transform=transform, download=True
            )
        case Datasets.IMAGE_NET:
            original_dataset = SafeImageNet(
                root=dataset_path, split="train", transform=transform
            )
        case _:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

    print(f"✅ Loaded {len(original_dataset)} samples of {dataset_name}")
    print(f"📏 Final input resolution: {input_size}x{input_size}, Model: {model_name}")
    return original_dataset


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_healthy_confident_indices(
    model_name: str, dataset_name: str
) -> dict[int, list[int]]:
    confident_index_path = Paths.get_confident_index_path(
        model_name=model_name, dataset_name=dataset_name
    )

    indices_dict = torch.load(confident_index_path, weights_only=False)

    assert isinstance(
        indices_dict, dict
    ), f"Expected dict[class -> list[index]], but got {type(indices_dict)}"

    total = sum(len(v) for v in indices_dict.values())
    print(
        f"Loaded confident clean indices per class from {confident_index_path}. Total indices = {total}"
    )

    return indices_dict


def load_confident_clean_samples(
    target_class: int,
    original_dataset,
    confident_clean_indices: dict,  # << now a dict[class] → [index list]
    partition: str,
    model_name: str,
    seed: int = 42,
    verbose: bool = True,
):
    """
    Load clean samples for a given class based on pre-saved confident indices.
    Works for CIFAR and ImageNet and avoids the previous ImageNet issue.
    """

    # ----------------------------------------
    # retrieve stored indices for this class
    # ----------------------------------------
    if target_class not in confident_clean_indices:
        raise ValueError(f"No confident indices available for class {target_class}")

    class_indices = confident_clean_indices[target_class]  # already class-pure

    # ----------------------------------------
    # TRAIN / TEST SPLIT
    # ----------------------------------------
    random.seed(seed)
    random.shuffle(class_indices)  # << now safe because class-only

    if partition == PartitionNames.TRAIN:
        n_required = 400
        selected = class_indices[:n_required]

    elif partition == PartitionNames.TEST:
        n_required = 100
        selected = class_indices[400:500]

    else:
        raise ValueError(f"Unsupported partition={partition}")

    if verbose:
        print(
            f"[Clean Loader] Class={target_class} | Partition={partition} | Loaded {len(selected)} clean samples"
        )

    # ----------------------------------------
    # CIFAR (native tensor dataset)
    # ----------------------------------------
    # ----------------------------------------
    # CIFAR / SVHN (native tensor datasets)
    # ----------------------------------------
    if isinstance(
        original_dataset, (datasets.CIFAR10, datasets.CIFAR100, datasets.SVHN)
    ):
        data = torch.stack([original_dataset[idx][0] for idx in selected])
        labels = [original_dataset[idx][1] for idx in selected]

        return MyCustomDataset(
            data_tensor=data,
            targets=labels,
            transform=None,
        )

    # ----------------------------------------
    # IMAGENET (image-path based dataset)
    # ----------------------------------------
    elif isinstance(original_dataset, SafeImageNet):
        input_size = 299 if model_name == Models.INCEPTION_V3 else 224
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

        transform = transforms.Compose(
            [
                transforms.Resize(input_size),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        paths = [original_dataset.samples[idx][0] for idx in selected]
        labels = [original_dataset.samples[idx][1] for idx in selected]

        return MyCustomDataset(
            image_paths=paths,
            targets=labels,
            transform=transform,
        )

    else:
        raise ValueError(f"Unsupported dataset type: {type(original_dataset)}")


def load_augmented_clean_samples(
    target_class: int,
    original_dataset,
    confident_clean_indices: dict,
    partition: str,
    model,
    model_name: str,
    aug_ctrl: AugmentationStrengthController,
    device: torch.device,
    seed: int = 42,
    verbose: bool = True,
):
    if target_class not in confident_clean_indices:
        raise ValueError(f"No confident indices for class {target_class}")

    model.eval()

    class_indices = confident_clean_indices[target_class]
    random.seed(seed)
    random.shuffle(class_indices)

    if partition == PartitionNames.TRAIN:
        selected = class_indices[:400]
    elif partition == PartitionNames.TEST:
        selected = class_indices[400:500]
    else:
        raise ValueError(f"Unsupported partition={partition}")

    data_out = []
    labels_out = []

    # ======================================================
    # CIFAR-10 / CIFAR-100
    # ======================================================
    if isinstance(
        original_dataset, (datasets.CIFAR10, datasets.CIFAR100, datasets.SVHN)
    ):
        for idx in selected:
            img, label = original_dataset[idx]

            if label != target_class:
                continue

            aug_img = augment_until_prediction_preserved(
                model=model,
                img=img.to(device),
                target_class=target_class,
                aug_ctrl=aug_ctrl,
                device=device,
                max_attempts=10
            )

            data_out.append(aug_img.cpu())
            labels_out.append(label)

        if verbose:
            print(
                f"[Clean Loader] Class={target_class} | "
                f"Partition={partition} | Loaded {len(data_out)} clean samples"
            )

        return MyCustomDataset(
            data_tensor=torch.stack(data_out),
            targets=labels_out,
        )

    # ======================================================
    # ImageNet (SafeImageNet)
    # ======================================================
    elif isinstance(original_dataset, SafeImageNet):
        input_size = 299 if model_name == Models.INCEPTION_V3 else 224
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

        for idx in selected:
            path, label = original_dataset.samples[idx]

            if label != target_class:
                continue

            img = Image.open(path).convert("RGB")
            img = transforms.Resize(input_size)(img)
            img = transforms.CenterCrop(input_size)(img)
            img = transforms.ToTensor()(img)

            aug_img = augment_until_prediction_preserved(
                model=model,
                img=img.to(device),
                target_class=target_class,
                aug_ctrl=aug_ctrl,
                device=device,
                max_attempts=10
            )

            aug_img = transforms.Normalize(mean, std)(aug_img.cpu())

            data_out.append(aug_img)
            labels_out.append(label)

        if verbose:
            print(
                f"[Clean Loader] Class={target_class} | "
                f"Partition={partition} | Loaded {len(data_out)} clean samples"
            )

        return MyCustomDataset(
            data_tensor=torch.stack(data_out),
            targets=labels_out,
        )

    else:
        raise ValueError(f"Unsupported dataset type: {type(original_dataset)}")


def load_adversarial_samples(
    attack_name: str,
    target_class: int,
    partition: str,
    model_name: str,
    dataset_name: str,
    seed: int = 42,
    verbose: bool = True,
) -> MyCustomDataset:

    n_required_samples = PARTITIONS.get(partition)
    adv_path = os.path.join(
        Paths.get_adv_images_path(
            attack_name=attack_name, model_name=model_name, dataset_name=dataset_name
        ),
        str(target_class),
        f"{partition}_adv.pt",
    )

    assert os.path.exists(adv_path), f'The path "{adv_path}" does not exist!'

    loaded = torch.load(adv_path)
    adv_tensor: torch.Tensor = loaded["adversarial"]  # expected [B,3,H,W]

    # Randomly sample required subset
    random.seed(seed)
    idxs = random.sample(range(len(adv_tensor)), n_required_samples)
    adv_tensor = adv_tensor[idxs].contiguous()
    assert len(adv_tensor) == n_required_samples

    # -------------------------------
    # Dataset-specific normalization & resize
    # -------------------------------
    if dataset_name in [Datasets.CIFAR_10, Datasets.CIFAR_100, Datasets.SVHN]:
        # keep 32x32 exactly
        transform = transforms.Compose(
            [
                transforms.Normalize(
                    mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761]
                ),
            ]
        )

        # apply normalization only (no resize!)
        adv_tensor = transform(adv_tensor)

    else:  # ImageNet models
        img_size = 299 if model_name == Models.INCEPTION_V3 else 224

        transform = transforms.Compose(
            [
                transforms.Resize(img_size),
                transforms.CenterCrop(img_size),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        resized = torch.zeros((n_required_samples, 3, img_size, img_size))
        for i in range(n_required_samples):
            resized[i] = transform(adv_tensor[i])
        adv_tensor = resized

    dataset = MyCustomDataset(
        data_tensor=adv_tensor,
        targets=[target_class] * n_required_samples,
    )

    if verbose:
        print(
            f"Loaded {n_required_samples} adversarial '{partition}' samples for attack '{attack_name}' class={target_class}"
        )

    return dataset


def load_augmented_adversarial_samples(
    attack_name: str,
    target_class: int,
    partition: str,
    model_name: str,
    dataset_name: str,
    model,
    aug_ctrl: AugmentationStrengthController,
    device: torch.device,
    seed: int = 42,
    verbose: bool = True,
) -> MyCustomDataset:

    n_required_samples = PARTITIONS.get(partition)
    adv_path = os.path.join(
        Paths.get_adv_images_path(
            attack_name=attack_name, model_name=model_name, dataset_name=dataset_name
        ),
        str(target_class),
        f"{partition}_adv.pt",
    )

    assert os.path.exists(adv_path), f'The path "{adv_path}" does not exist!'

    loaded = torch.load(adv_path)
    adv_tensor: torch.Tensor = loaded["adversarial"]

    random.seed(seed)
    idxs = random.sample(range(len(adv_tensor)), n_required_samples)
    adv_tensor = adv_tensor[idxs].contiguous()

    aug_adv = torch.zeros_like(adv_tensor)

    for i in range(n_required_samples):
        aug_adv[i] = augment_until_prediction_preserved(
            model=model,
            img=adv_tensor[i],
            target_class=target_class,
            aug_ctrl=aug_ctrl,
            device=device,
            max_attempts=10
        )

    # ---------- preprocessing ----------
    if dataset_name in [Datasets.CIFAR_10, Datasets.CIFAR_100, Datasets.SVHN]:
        aug_adv = transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761],
        )(aug_adv)

    else:
        img_size = 299 if model_name == Models.INCEPTION_V3 else 224
        resized = torch.zeros((n_required_samples, 3, img_size, img_size))
        for i in range(n_required_samples):
            resized[i] = transforms.CenterCrop(img_size)(
                transforms.Resize(img_size)(aug_adv[i])
            )
        aug_adv = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )(resized)

    return MyCustomDataset(
        data_tensor=aug_adv,
        targets=[target_class] * n_required_samples,
    )


def plot_confusion_matrix(
    y_true: list[int], y_pred: list[int], title: str, save_dir: str, file_name: str
):
    """
    Plots the confusion matrix for signature-based adversarial detection.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_fp = confusion_matrix(y_true, y_pred, labels=[0, 1])
    acc_fp = np.trace(cm_fp) / np.sum(cm_fp)

    sns.heatmap(cm_fp, annot=True, fmt="d", cmap="Greens", ax=ax)
    ax.set_title(f"{title}\nAccuracy: {acc_fp:.2%}")
    ax.set_xticklabels(["Benign", "Adversarial"])
    ax.set_yticklabels(["Benign", "Adversarial"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/{file_name}")
    plt.close()


def folder_and_files_exist(folder_path: str, required_files: list[str]) -> bool:
    """
    Check if a folder exists and contains all required files.

    Args:
        folder_path (str): Path to the folder.
        required_files (list): List of filenames that must be in the folder.

    Returns:
        bool: True if the folder and all files exist, False otherwise.
    """
    if not os.path.isdir(folder_path):
        return False

    for filename in required_files:
        file_path = os.path.join(folder_path, filename)
        if not os.path.isfile(file_path):
            return False

    return True


# ---------- Safe Collate Function ----------
def safe_collate(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return torch.empty(0), torch.empty(0)
    return torch.utils.data.dataloader.default_collate(batch)


def get_n_classes(dataset_name: str):
    # Returs total classes, selected classes
    match dataset_name:
        case Datasets.IMAGE_NET:
            return 1000, 11
        case Datasets.CIFAR_10:
            return 10, 10
        case Datasets.CIFAR_100:
            return 100, 25
        case Datasets.SVHN:
            return 10, 10  # 🔹 NEW


def select_random_classes(
    dataset_name: str, display_selected_classes: bool = True
) -> list[int]:

    n_total_classes, n_classes_required = get_n_classes(dataset_name=dataset_name)
    SEED = 42
    random.seed(SEED)
    torch.manual_seed(SEED)
    selected_classes = sorted(random.sample(range(n_total_classes), n_classes_required))

    if dataset_name == Datasets.IMAGE_NET:
        for bad_class in [167, 638, 754]:
            if bad_class in selected_classes:
                selected_classes.remove(bad_class)

    if display_selected_classes:
        print(f"Selected {len(selected_classes)} classes: {selected_classes}")

    return selected_classes


def select_non_belonging_samples(
    target_class: int, selected_classes: list[int], class_to_indices: dict
) -> list[int]:
    # All other classes except target
    other_classes = [cls for cls in selected_classes if cls != target_class]
    selected_indices = list(
        chain.from_iterable(class_to_indices.get(cls, []) for cls in other_classes)
    )
    return selected_indices


def denormalize(x, mean, std):
    """Undo ImageNet normalization (convert back to [0,1] space)."""
    mean = torch.tensor(mean).view(1, -1, 1, 1)
    std = torch.tensor(std).view(1, -1, 1, 1)
    return x * std + mean


# ImageNet mean/std
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def plot_images(
    images, preds=None, n=5, title="Generated Images", class_names=None, denorm=True
):
    images = images.detach().cpu()
    if denorm:
        images = denormalize(images, IMAGENET_MEAN, IMAGENET_STD).cpu()
        images = torch.clamp(images, 0, 1)

    B = images.size(0)
    n = min(n, B)

    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axes = [axes]

    for i in range(n):
        img = images[i].permute(1, 2, 0).numpy()
        axes[i].imshow(img)
        axes[i].axis("off")

        label_text = ""
        if preds is not None:
            prd = preds[i].item() if torch.is_tensor(preds) else preds[i]
            if label_text:
                label_text += "\n"
            label_text += f"Pred: {class_names[prd] if class_names else prd}"
        if label_text:
            axes[i].set_title(label_text, fontsize=10)

    fig.suptitle(title)
    plt.tight_layout()
    plt.close()


# ---------- Safe Dataset Wrapper ----------
class SafeImageNet(torchvision.datasets.ImageNet):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except (OSError, ValueError):
            return None


class AugmentedTaggedDataset(torch.utils.data.Dataset):
    """Wrapper: underlying dataset + (x,y) → aug_transform(x), y, is_adv_flag."""

    def __init__(self, base_ds, is_adv: bool, aug_transform=None):
        self.base_ds = base_ds
        self.is_adv = is_adv
        self.aug_transform = aug_transform

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y = self.base_ds[idx]
        if self.aug_transform is not None:
            x = self.aug_transform(x)
        return x, y, int(self.is_adv)


class TaggedDataset(torch.utils.data.Dataset):
    """Simple (x,y) → (x,y,is_adv)."""

    def __init__(self, base_ds, is_adv: bool):
        self.base_ds = base_ds
        self.is_adv = is_adv

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y = self.base_ds[idx]
        return x, y, int(self.is_adv)


def evaluate(y_true, y_pred, name: str, save_dir: str, file_name: str):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"--- {name} Detection ---")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall: {recall_score(y_true, y_pred):.4f}")
    print(f"F1: {f1_score(y_true, y_pred):.4f}")
    print(f"Specificity: {tn / (tn + fp):.4f}" if (tn + fp) > 0 else "Specificity: 0")
    plot_confusion_matrix(
        y_true=y_true, y_pred=y_pred, title=name, save_dir=save_dir, file_name=file_name
    )


@torch.no_grad()
def plot_clean_and_adversarial_samples(
    model_name: str,
    dataset_name: str,
    attack_name: str,
    target_class: int,
    device: torch.device,
    save_path: str = "sample_visualization.png",
):
    # -------------------------------
    # Load model & dataset
    # -------------------------------
    model = load_pretrained_model(model_name, False, device)
    dataset = load_original_dataset(dataset_name, model_name)

    confident_indices = load_healthy_confident_indices(model_name, dataset_name)

    # -------------------------------
    # Load clean samples
    # -------------------------------
    clean_ds = load_confident_clean_samples(
        target_class=target_class,
        original_dataset=dataset,
        confident_clean_indices=confident_indices,
        partition=PartitionNames.TEST,
        model_name=model_name,
        verbose=False,
    )

    clean_imgs = torch.stack([clean_ds[i][0] for i in range(5)])

    # -------------------------------
    # Load adversarial samples
    # -------------------------------
    adv_ds = load_adversarial_samples(
        attack_name=attack_name,
        target_class=target_class,
        partition=PartitionNames.TEST,
        model_name=model_name,
        dataset_name=dataset_name,
        verbose=False,
    )

    adv_imgs = torch.stack([adv_ds[i][0] for i in range(5)])

    # -------------------------------
    # Combine for visualization
    # -------------------------------
    all_imgs = torch.cat([clean_imgs, adv_imgs], dim=0)

    titles = ["Clean"] * 5 + ["Adversarial"] * 5

    # -------------------------------
    # Plot
    # -------------------------------
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))

    for i in range(10):
        r, c = divmod(i, 5)
        img = all_imgs[i]

        if dataset_name == Datasets.IMAGE_NET:
            img = denormalize(img.unsqueeze(0), IMAGENET_MEAN, IMAGENET_STD)[0]

        img = img.permute(1, 2, 0).cpu().clamp(0, 1)

        axes[r, c].imshow(img)
        axes[r, c].set_title(titles[i])
        axes[r, c].axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved visualization to {save_path}")



def safe_collate(batch):
    """
    Drop any None samples before using default_collate.
    Protects against any underlying dataset occasionally returning None.
    """
    batch = [b for b in batch if b is not None and b[0] is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)
