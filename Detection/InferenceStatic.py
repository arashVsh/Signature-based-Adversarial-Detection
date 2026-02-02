import torch
from torch.utils.data import ConcatDataset, DataLoader
import os
from torchvision.datasets import ImageNet
from tqdm import tqdm
from Constants import PartitionNames
from Detection.Bank import Bank
from Detection.ActivationExtractors import ActivationExtractor
from Utils import (
    load_adversarial_samples,
    load_healthy_confident_indices,
    load_confident_clean_samples,
    release_memory,
    evaluate,
    TaggedDataset,
)


def inference_static(
    model: torch.nn.Module,
    model_name: str,
    dataset_name: str,
    attack_name: str,
    all_banks: dict[int, Bank],
    batch_size: int,
    n_last_layers: int,
    n_used_individual_RFs: int,
    n_used_joint_RFs: int,
    acceptable_classes: list[int],
    original_dataset: ImageNet,
    static_save_path: str,
    device: torch.device,
    alpha: float,
) -> dict[int, Bank]:
    """
    Run static inference without any continual updates.
    Saves:
      - Overall confusion matrices (all classes)
      - Per-target-class confusion matrices
    """

    # --------------------------------------------------
    # Global buffers (ALL classes)
    # --------------------------------------------------
    y_true_fp = []
    y_pred_ind = []
    y_pred_joint = []
    y_pred_comb = []

    os.makedirs(static_save_path, exist_ok=True)

    confident_clean_indices = load_healthy_confident_indices(
        model_name=model_name,
        dataset_name=dataset_name,
    )

    target_classes = sorted([c for c in all_banks.keys() if c in acceptable_classes])

    # ==================================================
    # Per-class loop
    # ==================================================
    for target_class in target_classes:
        print(f"\n[Static Inference] Target class {target_class}")

        extractor = ActivationExtractor(
            model,
            n_last_layers=n_last_layers,
            params_threshold=1000,
        )

        # --------------------------------------------------
        # Per-class buffers
        # --------------------------------------------------
        y_true_c = []
        y_ind_c = []
        y_joint_c = []
        y_comb_c = []

        # --------------------------------------------------
        # Load datasets
        # --------------------------------------------------
        clean_test_set = load_confident_clean_samples(
            target_class=target_class,
            original_dataset=original_dataset,
            confident_clean_indices=confident_clean_indices,
            partition=PartitionNames.TEST,
            model_name=model_name,
            verbose=False,
        )

        adv_test_set = load_adversarial_samples(
            attack_name=attack_name,
            target_class=target_class,
            model_name=model_name,
            dataset_name=dataset_name,
            partition=PartitionNames.TEST,
            verbose=False,
        )

        assert (
            clean_test_set[0][0].shape == adv_test_set[0][0].shape
        ), "Clean and adversarial sample shapes do not match!"

        mixed_test_set = ConcatDataset(
            [
                TaggedDataset(clean_test_set, is_adv=False),
                TaggedDataset(adv_test_set, is_adv=True),
            ]
        )

        test_loader = DataLoader(
            mixed_test_set,
            batch_size=batch_size,
            shuffle=False,
        )

        del clean_test_set, adv_test_set, mixed_test_set
        release_memory()

        # --------------------------------------------------
        # Inference
        # --------------------------------------------------
        with torch.no_grad():
            pbar = tqdm(
                test_loader,
                desc=f"Class {target_class}",
                unit="batch",
                dynamic_ncols=True,
            )

            for images, _, is_adv_flags in pbar:
                images = images.to(device)

                extractor.reset()
                _ = model(images)

                batch_acts = [
                    torch.cat([act[b].flatten().cpu() for act in extractor.activations])
                    for b in range(images.size(0))
                ]
                batch_mat = torch.stack(batch_acts)

                preds_ind, preds_joint, preds_comb = all_banks[target_class].detect(
                    test_matrix=batch_mat,
                    n_used_individual_RFs=n_used_individual_RFs,
                    n_used_joint_RFs=n_used_joint_RFs,
                    alpha=alpha,
                    threshold=0.5,
                )

                # ---- global buffers
                y_true_fp.extend(is_adv_flags.tolist())
                y_pred_ind.extend(preds_ind)
                y_pred_joint.extend(preds_joint)
                y_pred_comb.extend(preds_comb)

                # ---- per-class buffers
                y_true_c.extend(is_adv_flags.tolist())
                y_ind_c.extend(preds_ind)
                y_joint_c.extend(preds_joint)
                y_comb_c.extend(preds_comb)

                del batch_acts, batch_mat
                release_memory()

        extractor.remove_hooks()
        del extractor

        # --------------------------------------------------
        # Save per-class confusion matrices
        # --------------------------------------------------
        class_save_root = os.path.join(static_save_path, f"{target_class}")
        os.makedirs(class_save_root, exist_ok=True)

        evaluate(
            y_true=y_true_c,
            y_pred=y_ind_c,
            name=f"Individual RF (Class {target_class})",
            save_dir=class_save_root,
            file_name="individual.png",
        )
        evaluate(
            y_true=y_true_c,
            y_pred=y_joint_c,
            name=f"Joint RF (Class {target_class})",
            save_dir=class_save_root,
            file_name="joint.png",
        )
        evaluate(
            y_true=y_true_c,
            y_pred=y_comb_c,
            name=f"Combined RF (α={alpha}) (Class {target_class})",
            save_dir=class_save_root,
            file_name="combined.png",
        )

    # ==================================================
    # Final global evaluation (ALL classes)
    # ==================================================
    print("\nFinal Static Evaluation (All Classes):")

    evaluate(
        y_true=y_true_fp,
        y_pred=y_pred_ind,
        name="Individual RF Only (static)",
        save_dir=static_save_path,
        file_name="individual.png",
    )
    evaluate(
        y_true=y_true_fp,
        y_pred=y_pred_joint,
        name="Joint RF Only (static)",
        save_dir=static_save_path,
        file_name="joint.png",
    )
    evaluate(
        y_true=y_true_fp,
        y_pred=y_pred_comb,
        name=f"Combined RF (static, α={alpha})",
        save_dir=static_save_path,
        file_name="combined.png",
    )

    return all_banks
