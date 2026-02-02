import torch
from torchvision.datasets import ImageNet
from tqdm import tqdm
from Constants import PartitionNames
from Detection.OldBank import PaperBank
from Detection.ActivationExtractors import ActivationExtractor
from Utils import (
    load_adversarial_samples,
    load_healthy_confident_indices,
    load_confident_clean_samples,
    release_memory,
    evaluate,
    TaggedDataset,
)
import os
from torch.utils.data import ConcatDataset, DataLoader


def inference_static_paper(
    model: torch.nn.Module,
    model_name: str,
    dataset_name: str,
    attack_name: str,
    all_banks: dict[int, PaperBank],
    batch_size: int,
    n_last_layers: int,
    acceptable_classes: list[int],
    original_dataset: ImageNet,
    static_save_path: str,
    device: torch.device,
    *,
    k_signatures: int = 20,
) -> dict[int, PaperBank]:
    """
    Paper-faithful static inference for Neural Signatures.

    Decision rule:
        Likelihood-ratio test (main rule in the paper)

    Saves:
      - One confusion matrix per target class
      - One global confusion matrix (all classes)
    """

    # --------------------------------------------------
    # Global buffers (ALL classes)
    # --------------------------------------------------
    y_true_all = []
    y_pred_all = []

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
        print(f"\n[Neural FP Inference] Target class {target_class}")

        extractor = ActivationExtractor(
            model,
            n_last_layers=n_last_layers,
            params_threshold=1000,
        )

        # --------------------------------------------------
        # Per-class buffers
        # --------------------------------------------------
        y_true_c = []
        y_pred_c = []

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

                # --- PAPER DECISION RULE ---
                preds = all_banks[target_class].detect(
                    test_matrix=batch_mat,
                    k_signatures=k_signatures,
                )

                y_true_all.extend(is_adv_flags.tolist())
                y_pred_all.extend(preds)

                y_true_c.extend(is_adv_flags.tolist())
                y_pred_c.extend(preds)

                del batch_acts, batch_mat
                release_memory()

        extractor.remove_hooks()
        del extractor

        # --------------------------------------------------
        # Save per-class confusion matrix
        # --------------------------------------------------
        class_save_root = os.path.join(static_save_path, f"{target_class}")
        os.makedirs(class_save_root, exist_ok=True)

        evaluate(
            y_true=y_true_c,
            y_pred=y_pred_c,
            name=f"Neural Signatures (Class {target_class})",
            save_dir=class_save_root,
            file_name="neural_fp.png",
        )

    # ==================================================
    # Global evaluation (ALL classes)
    # ==================================================
    print("\nFinal Neural Signatures Evaluation (All Classes):")

    evaluate(
        y_true=y_true_all,
        y_pred=y_pred_all,
        name="Neural Signatures (Static)",
        save_dir=static_save_path,
        file_name="neural_fp.png",
    )

    return all_banks
