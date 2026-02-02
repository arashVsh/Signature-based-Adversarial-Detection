import os
from typing import List, Dict, Optional
from collections import defaultdict
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from PIL import ImageFile
from Utils import (
    plot_images,
    release_memory,
    folder_and_files_exist,
    select_non_belonging_samples,  # no longer required to import
)
from Constants import Paths, Models, Datasets, Attacks, PARTITIONS
import random

# Allow loading of truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True


def _build_class_to_indices_once(dataset) -> Dict[int, List[int]]:
    """
    Build mapping class_id -> list of dataset indices.
    Single pass; robust to common torchvision dataset attributes.
    """
    class_to_indices = defaultdict(list)
    L = len(dataset)
    try:
        # Try fastest access paths first (avoid loading images if dataset exposes metadata)
        if hasattr(dataset, "samples") and isinstance(dataset.samples, list):
            # ImageFolder-like datasets
            for idx, (path, label) in enumerate(dataset.samples):
                class_to_indices[label].append(idx)
        elif hasattr(dataset, "targets") and isinstance(dataset.targets, (list, tuple)):
            # CIFAR-like datasets
            for idx, label in enumerate(dataset.targets):
                class_to_indices[label].append(idx)
        else:
            # Fallback: index and ask dataset[i] — may load images but done only once
            for idx in range(L):
                try:
                    item = dataset[idx]
                    if isinstance(item, tuple) and len(item) >= 2:
                        _, label = item[:2]
                        class_to_indices[int(label)].append(idx)
                except Exception:
                    # corrupted sample -> skip
                    continue
    except Exception:
        # ultimate fallback: iterate and attempt reading labels
        for idx in range(L):
            try:
                item = dataset[idx]
                if isinstance(item, tuple) and len(item) >= 2:
                    _, label = item[:2]
                    class_to_indices[int(label)].append(idx)
            except Exception:
                continue

    return dict(class_to_indices)


def attack_manager(
    model: torch.nn.Module,
    model_name: str,
    dataset_name: str,
    original_dataset,  # full dataset object (indexable)
    device: torch.device,
    target_classes: List[int],  # list of target class ids to generate attacks for
    class_to_indices: Optional[
        Dict[int, List[int]]
    ],  # map class -> list of sample indices (optional)
    attack_name: str,
    max_iter: int,
    confidence_threshold: float,
    force_attack: bool = False,
    required_files: List[str] = None,
) -> int:
    """
    Manage adversarial example generation for multiple target classes and partitions.

    If class_to_indices is None, build it once from dataset.
    """
    assert isinstance(target_classes, (list, tuple)), "target_classes must be a list"
    required_files = required_files or []

    # Build class->indices mapping lazily once if not provided
    if dataset_name == Datasets.CIFAR_10 or dataset_name == Datasets.CIFAR_100:
        batch_size = 32
    else:
        batch_size = 16

    if class_to_indices is None:
        print("🔧 Building class->indices mapping from dataset (one-time)...")
        class_to_indices = _build_class_to_indices_once(original_dataset)
        print(f"🔧 Mapping built: {len(class_to_indices)} classes found.")

    def make_loader(subset):
        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            drop_last=True,
        )

    adv_root_folder = Paths.get_adv_images_path(
        attack_name=attack_name, dataset_name=dataset_name, model_name=model_name
    )

    if model_name == Models.INCEPTION_V3:
        epsilon = 0.04
        alpha = 0.01
    else:
        epsilon = 0.1
        alpha = 0.025

    # iterate target classes
    for target_class in target_classes:
        adv_images_folder = f"{adv_root_folder}/{target_class}/"
        print(f"adv_images_folder: {adv_images_folder}")
        if (not force_attack) and folder_and_files_exist(
            folder_path=adv_images_folder, required_files=required_files
        ):
            print(
                f"Skipped class {target_class} as it already has a folder with required files."
            )
            continue

        print(
            f"\n************************ Class {target_class} ************************"
        )
        os.makedirs(adv_images_folder, exist_ok=True)

        selected_indices: list[int] = select_non_belonging_samples(
            target_class=target_class,
            selected_classes=target_classes,
            class_to_indices=class_to_indices,
        )

        candidates = Subset(original_dataset, selected_indices)
        print(
            f"Number of candidate samples not belonging to class {target_class}: {len(candidates)}"
        )

        # select indices of samples that do NOT belong to target_class
        # If selected_classes provided -> limit to those classes (except target)
        if target_classes:
            other_classes = [cls for cls in target_classes if cls != target_class]
        else:
            other_classes = [
                cls for cls in class_to_indices.keys() if cls != target_class
            ]

        # flatten indices
        selected_indices = []
        for cls in other_classes:
            selected_indices.extend(class_to_indices.get(cls, []))

        if not selected_indices:
            raise RuntimeError(
                f"No candidate indices found for class {target_class} — check dataset / selected_classes."
            )

        random.shuffle(selected_indices)
        candidates = Subset(original_dataset, selected_indices)
        print(f"Non-{target_class} candidates: {len(candidates)}")

        # loader over the entire candidate subset (we will keep a running total_seen)

        loader = make_loader(candidates)

        # bookkeeping variables that persist across partitions for this class
        show_images_once = False

        # For each partition, we keep collecting successful adversarial samples until
        # we have n_required_samples for that partition.

        start_index = 0
        for partition, n_required_samples in PARTITIONS.items():
            if n_required_samples <= 0:
                continue

            adv_images = []  # list of tensors (1 x C x H x W)
            true_labels = []
            sum_adversarial_conf = 0.0
            n_processed_for_partition = 0
            total_seen = 0

            for images, labels in tqdm(
                loader,
                desc=f"Generating {n_required_samples} adversarial examples for class {target_class}, partition {partition}",
            ):
                n_images_in_the_batch = images.size(0)

                # skip batches until we reach start_index
                if total_seen < start_index:
                    total_seen += n_images_in_the_batch
                    continue

                # move to device
                images = images.to(device)
                labels = labels.to(device)

                # choose attack and run
                match attack_name:
                    case Attacks.IFGSM:
                        from MyAttacks.IFGSM import targeted_ifgsm_attack_batch

                        adv_batch, confs, done_mask = targeted_ifgsm_attack_batch(
                            model=model,
                            images=images,
                            target_class=target_class,
                            device=device,
                            max_iter=max_iter,
                            epsilon=epsilon,
                            alpha=alpha,
                            confidence_threshold=confidence_threshold,
                        )

                    case Attacks.PGD:
                        from MyAttacks.PGD import targeted_pgd_attack

                        adv_batch, confs, done_mask = targeted_pgd_attack(
                            model=model,
                            images=images,
                            target_class=target_class,
                            device=device,
                            max_iter=max_iter,
                            epsilon=epsilon,
                            alpha=alpha,
                            confidence_threshold=confidence_threshold,
                        )

                    case Attacks.APGD:
                        from MyAttacks.APGD import targeted_apgd_attack

                        adv_batch, confs, done_mask = targeted_apgd_attack(
                            model=model,
                            images=images,
                            target_class=target_class,
                            device=device,
                            max_iter=max_iter,
                            epsilon=epsilon,
                            confidence_threshold=confidence_threshold,
                        )

                    case Attacks.CW:
                        from MyAttacks.CW import targeted_cw_l2_attack

                        adv_batch, confs, done_mask = targeted_cw_l2_attack(
                            model=model,
                            images=images,
                            target_class=target_class,
                            device=device,
                            confidence_threshold=confidence_threshold,
                        )

                    case Attacks.FLOW_BASED:
                        from MyAttacks.FlowBased import targeted_spatial_attack_batch

                        adv_batch, confs, done_mask = targeted_spatial_attack_batch(
                            model=model,
                            images=images,
                            target_class=target_class,
                            device=device,
                            max_iter=max_iter,
                            confidence_threshold=confidence_threshold,
                        )

                    case _:
                        raise ValueError(f"Unsupported Attack: {attack_name}")

                # optional: show a single batch of generated adv images (once per class)
                if show_images_once:
                    try:
                        outputs = model(adv_batch)
                        preds = outputs.argmax(dim=1)
                        plot_images(
                            adv_batch,
                            preds=preds,
                            n=5,
                            title=f"Images generated by {attack_name} for target class {target_class}",
                        )
                    except Exception as e:
                        print(f"Warning: plotting failed: {e}")
                    show_images_once = False

                # keep successful adversarial samples from this batch
                for i in range(n_images_in_the_batch):
                    if done_mask[i]:
                        adv_images.append(adv_batch[i].unsqueeze(0).cpu())
                        true_labels.append(labels[i].unsqueeze(0).cpu())
                        sum_adversarial_conf += float(confs[i].item())

                # bookkeeping
                n_processed_for_partition += n_images_in_the_batch
                total_seen += n_images_in_the_batch

                # free batch-level tensors asap
                del images, labels, adv_batch, confs, done_mask
                release_memory()

                # check if we have enough successful adversarial samples for this partition
                if len(adv_images) >= n_required_samples:
                    print(
                        f"✅ Partition '{partition}' done for class {target_class}: collected {len(adv_images)} successful adversarials from {n_processed_for_partition} seen in this partition loop."
                    )
                    print(
                        f"Attack success rate (partition): {len(adv_images) / max(1, n_processed_for_partition):.4f}"
                    )
                    avg_conf = sum_adversarial_conf / len(adv_images)
                    print(f"🎯 Average target confidence (partition): {avg_conf:.4f}")
                    break

            # slice to required size (in case we collected more)
            adv_images = adv_images[:n_required_samples]
            true_labels = true_labels[:n_required_samples]

            if len(adv_images) != n_required_samples:
                raise AssertionError(
                    f"Expected {n_required_samples} adversarial samples for class {target_class} partition '{partition}', got {len(adv_images)}"
                )

            # save results for this partition
            save_path = os.path.join(adv_images_folder, f"{partition}_adv.pt")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(
                {
                    "labels": torch.cat(true_labels),
                    "adversarial": torch.cat(adv_images),
                },
                save_path,
            )
            print(f"💾 Saved {len(adv_images)} adversarial samples to {save_path}")

            # update start_index so next partition continues where we left off
            start_index = total_seen

            # free partition-level lists and run garbage collection
            del adv_images, true_labels
            release_memory()

        # end partitions for this class

        # free class-level objects
        del candidates, selected_indices, loader
        release_memory()

    # end target_classes loop

    # final tidy
    release_memory()
