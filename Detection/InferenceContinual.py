import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
import os
from Detection.BankManager import BankManager
from tqdm import tqdm
from Constants import PartitionNames, Attacks, Paths
from Detection.ActivationExtractors import ActivationExtractor
from Utils import (
    load_adversarial_samples,
    load_confident_clean_samples,
    load_healthy_confident_indices,
    AugmentationStrengthController,
    TaggedDataset,
    safe_collate,
    release_memory,
    load_augmented_adversarial_samples,
    load_augmented_clean_samples,
    augment_tensor,
    evaluate,
)


aug_ctrl = AugmentationStrengthController(
    start=0.0,
    step=0.01,
    max_strength=0.3,  # IMPORTANT: cap for continual training
)


# ===============================================================
# 1. Balanced Augmentation Dataset
# ===============================================================
class BalancedAugmentedTaggedDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, is_adv: bool, aug_transform, length: int):
        self.base_ds = base_ds
        self.is_adv = is_adv
        self.aug_transform = aug_transform
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        base_idx = idx % len(self.base_ds)
        x, y = self.base_ds[base_idx]
        if self.aug_transform is not None:
            x = self.aug_transform(x)
        return x, y, int(self.is_adv)


# ===============================================================
# 3. Evaluate Results
# ===============================================================
def evaluate_continual_on_original_tasks(
    manager: BankManager,
    model: nn.Module,
    model_name: str,
    dataset_name: str,
    attack_name: str,
    target_class: int,
    original_dataset,
    confident_clean_indices: dict[int, list[int]],
    batch_size: int,
    n_last_layers: int,
    alpha: float,
    device: torch.device,
) -> None:

    # ---- Reload confident clean indices for correctness ----
    confident_clean_indices = load_healthy_confident_indices(
        model_name=model_name,
        dataset_name=dataset_name,
    )

    # ---- Build new attack stream ----
    attacks = [Attacks.IFGSM, Attacks.PGD, Attacks.APGD, Attacks.CW, Attacks.FLOW_BASED]
    new_attacks = [a for a in attacks if a != attack_name]
    taggedDatasets: list[TaggedDataset] = []

    for new_attack in new_attacks:
        adv_test_set = load_adversarial_samples(
            attack_name=new_attack,
            target_class=target_class,
            model_name=model_name,
            dataset_name=dataset_name,
            partition=PartitionNames.TEST,
            verbose=False,
        )
        taggedDatasets.append(TaggedDataset(adv_test_set, True))
        del adv_test_set

        clean_test_set = load_confident_clean_samples(
            target_class=target_class,
            original_dataset=original_dataset,
            confident_clean_indices=confident_clean_indices,
            model_name=model_name,
            partition=PartitionNames.TEST,
        )
        taggedDatasets.append(TaggedDataset(clean_test_set, False))
        del clean_test_set

    # ---- DataLoader ----
    test_stream = ConcatDataset(taggedDatasets)
    test_loader = DataLoader(
        test_stream, batch_size=batch_size, shuffle=True, collate_fn=safe_collate
    )

    # ---- Storage for predictions ----
    y_true_fp, y_pred_ind, y_pred_joint, y_pred_comb = [], [], [], []

    extractor = ActivationExtractor(model, n_last_layers=n_last_layers)

    # ---- Evaluation loop: NO continual updates ----
    with torch.no_grad():

        pbar = tqdm(
            test_loader,
            desc=f"[Evaluation] Class {target_class}",
            unit="batch",
            dynamic_ncols=True,
        )

        for images, _, is_adv_flags in pbar:
            images = images.to(device)

            extractor.activations.clear()
            _ = model(images)

            # build activation matrix
            batch_acts = [
                torch.cat([act[b].flatten().cpu() for act in extractor.activations])
                for b in range(images.size(0))
            ]
            batch_mat = torch.stack(batch_acts).to(device)

            # ---- Inference using BankManager ----
            ind_conf, joint_conf, comb_conf = manager.confidence_scores(batch_mat)
            preds_ind = (ind_conf >= 0.5).astype(int)
            preds_joint = (joint_conf >= 0.5).astype(int)
            preds_comb = (comb_conf >= 0.5).astype(int)

            y_true_fp.extend(is_adv_flags.tolist())
            y_pred_ind.extend(preds_ind)
            y_pred_joint.extend(preds_joint)
            y_pred_comb.extend(preds_comb)

            del batch_acts, batch_mat
            release_memory()

        extractor.remove_hooks()
        del extractor

    # ---- Final Evaluation ----
    print("\nFinal Evaluation (BankManager on original task):")
    results_save_root = f"{Paths.get_continual_on_original_results_path(model_name=model_name, dataset_name=dataset_name, attack_name=attack_name)}/{target_class}"
    evaluate(
        y_true=y_true_fp,
        y_pred=y_pred_ind,
        name="Individual RF Only (BankManager-ind)",
        save_dir=results_save_root,
        file_name="individual.png",
    )
    evaluate(
        y_true=y_true_fp,
        y_pred=y_pred_joint,
        name="Joint RF Only (BankManager-joint)",
        save_dir=results_save_root,
        file_name="joint.png",
    )
    evaluate(
        y_true=y_true_fp,
        y_pred=y_pred_comb,
        name=f"Combined RF (α={alpha})",
        save_dir=results_save_root,
        file_name="combined.png",
    )


def moderate_augment(img: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
    return augment_tensor(img, strength=strength)


# Fixed-strength controller for evaluation
eval_aug_ctrl = AugmentationStrengthController(
    start=0.3,  # moderate strength
    step=0.0,  # NO growth during evaluation
    max_strength=0.3,
)


def evaluate_continual_on_new_tasks(
    manager: BankManager,
    model: nn.Module,
    model_name: str,
    dataset_name: str,
    attack_name: str,
    target_class: int,
    original_dataset,
    confident_clean_indices: dict[int, list[int]],
    batch_size: int,
    n_last_layers: int,
    alpha: float,
    device: torch.device,
) -> None:

    results_save_root = f"{Paths.get_continual_on_continual_results_path(dataset_name=dataset_name, attack_name=attack_name, model_name=model_name)}/{target_class}"
    os.makedirs(results_save_root, exist_ok=True)

    adv_save = os.path.join(results_save_root, "moderate_adv.pt")
    clean_save = os.path.join(results_save_root, "moderate_clean.pt")

    # --------------------------------------------------
    # Fixed evaluation augmentation controller
    # (constant moderate strength)
    # --------------------------------------------------
    eval_aug_ctrl = AugmentationStrengthController(
        start=0.3,
        step=0.0,
        max_strength=0.3,
    )

    # --------------------------------------------------
    # Define attacks once
    # --------------------------------------------------
    attacks = [
        Attacks.FLOW_BASED,
        Attacks.CW,
        Attacks.APGD,
        Attacks.PGD,
        Attacks.IFGSM,
    ]
    new_attacks = [a for a in attacks if a != attack_name]

    per_attack = 100
    n_adv_needed = per_attack * len(new_attacks)
    n_clean_needed = n_adv_needed

    # ==================================================
    # Helper: robustly extract imgs from a batch
    # ==================================================
    def _get_imgs_from_batch(batch):
        # batch could be: (imgs, labels) or (imgs, labels, flags) or list/tuple
        if isinstance(batch, (list, tuple)):
            return batch[0]
        return batch

    # ==================================================
    # 1) LOAD OR GENERATE ADV SAMPLES (100 per new attack)
    # ==================================================
    if os.path.exists(adv_save):
        print("[Eval] Loading saved moderate adversarial samples")
        adv_imgs = torch.load(adv_save, map_location="cpu")
    else:
        print(
            f"[Eval] Generating {per_attack} adv samples per new attack "
            f"(total {n_adv_needed})"
        )
        adv_imgs_list = []

        with torch.no_grad():
            for new_attack in new_attacks:
                # IMPORTANT:
                # Your loader must generate at least `per_attack` samples.
                # If Partitions.TEST is smaller than 100 in your PARTITIONS dict,
                # increase it or add a dedicated "EVAL" partition.
                adv_set = load_augmented_adversarial_samples(
                    attack_name=new_attack,
                    target_class=target_class,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    partition=PartitionNames.TEST,
                    model=model,
                    aug_ctrl=eval_aug_ctrl,
                    device=device,
                    verbose=False,
                )

                loader = DataLoader(adv_set, batch_size=batch_size, shuffle=False)

                collected = 0
                for batch in loader:
                    imgs = _get_imgs_from_batch(batch)  # [B,3,H,W]
                    adv_imgs_list.append(imgs.cpu())
                    collected += imgs.size(0)
                    if collected >= per_attack:
                        break

                if collected < per_attack:
                    raise RuntimeError(
                        f"[Eval] Not enough adversarial samples for attack={new_attack}. "
                        f"Needed {per_attack}, got {collected}. "
                        f"Fix: make your TEST partition >= 100 or create an EVAL partition."
                    )

        adv_imgs = torch.cat(adv_imgs_list, dim=0)[:n_adv_needed].contiguous()
        torch.save(adv_imgs, adv_save)
        print(
            f"[Eval] Saved {len(adv_imgs)} moderate adversarial samples -> {adv_save}"
        )

    # ==================================================
    # 2) LOAD OR GENERATE CLEAN SAMPLES (match adv count)
    #    Clean must be correctly classified as target_class
    # ==================================================
    if os.path.exists(clean_save):
        print("[Eval] Loading saved moderate clean samples")
        clean_imgs = torch.load(clean_save, map_location="cpu")
    else:
        print(
            f"[Eval] Generating clean samples to match adversarial count "
            f"(total {n_clean_needed})"
        )
        clean_imgs_list = []

        # This loader must enforce prediction-preserving clean augmentation
        for new_attack in new_attacks:
            clean_set = load_augmented_clean_samples(
                target_class=target_class,
                original_dataset=original_dataset,
                confident_clean_indices=confident_clean_indices,
                model_name=model_name,
                model=model,
                device=device,
                partition=PartitionNames.TEST,
                aug_ctrl=eval_aug_ctrl,
                verbose=False,
            )

            loader = DataLoader(clean_set, batch_size=batch_size, shuffle=False)
            for batch in loader:
                imgs = _get_imgs_from_batch(batch)
                clean_imgs_list.append(imgs.cpu())

        clean_imgs = torch.cat(clean_imgs_list, dim=0)[:n_clean_needed].contiguous()
        torch.save(clean_imgs, clean_save)
        print(f"[Eval] Saved {len(clean_imgs)} moderate clean samples -> {clean_save}")

    # ==================================================
    # 3) FINAL EVALUATION ON MODERATE AUGMENTED SET
    # ==================================================
    # ==================================================
    # 3) FINAL EVALUATION ON MODERATE AUGMENTED SET
    # ==================================================
    if len(adv_imgs) == 0 or len(adv_imgs) != len(clean_imgs):
        print(f"len(adv_imgs): {len(adv_imgs)} | len(clean_imgs) = {len(clean_imgs)}")
        return

    n = min(len(adv_imgs), len(clean_imgs))
    adv_imgs = adv_imgs[:n]
    clean_imgs = clean_imgs[:n]

    images = torch.cat([adv_imgs, clean_imgs], dim=0)
    labels = [1] * len(adv_imgs) + [0] * len(clean_imgs)

    extractor = ActivationExtractor(model, n_last_layers=n_last_layers)

    # -------- prediction storage --------
    y_pred_ind_cont, y_pred_joint_cont, y_pred_comb_cont = [], [], []
    y_pred_ind_stat, y_pred_joint_stat, y_pred_comb_stat = [], [], []

    static_bank = manager.banks[0]

    with torch.no_grad():
        loader = DataLoader(images, batch_size=batch_size, shuffle=False)

        for imgs in loader:
            imgs = imgs.to(device)

            extractor.activations.clear()
            _ = model(imgs)

            acts = extractor.activations
            mat = torch.stack(
                [
                    torch.cat([act[b].flatten().cpu() for act in acts])
                    for b in range(imgs.size(0))
                ]
            ).to(device)

            # -------- Continual manager --------
            ind_c, joint_c, comb_c = manager.confidence_scores(mat)
            y_pred_ind_cont.extend((ind_c >= 0.5).astype(int))
            y_pred_joint_cont.extend((joint_c >= 0.5).astype(int))
            y_pred_comb_cont.extend((comb_c >= 0.5).astype(int))

            # -------- Static bank --------
            ind_s, joint_s, comb_s = static_bank.confidence_scores(
                mat,
                n_used_individual_RFs=manager.n_used_individual_RFs,
                n_used_joint_RFs=manager.n_used_joint_RFs,
                alpha=alpha,
            )
            y_pred_ind_stat.extend((ind_s >= 0.5).astype(int))
            y_pred_joint_stat.extend((joint_s >= 0.5).astype(int))
            y_pred_comb_stat.extend((comb_s >= 0.5).astype(int))

    extractor.remove_hooks()
    del extractor
    release_memory()

    print(
        "\n[Evaluation] Moderate Augmented Samples "
        f"(adv={len(adv_imgs)}, clean={len(clean_imgs)})"
    )

    # ==================================================
    # 4) SAVE CONFUSION MATRICES
    # ==================================================

    # ---- Continual ----
    evaluate(
        y_true=labels,
        y_pred=y_pred_ind_cont,
        name="Individual RF (continual)",
        save_dir=results_save_root,
        file_name="moderate_individual_continual.png",
    )
    evaluate(
        y_true=labels,
        y_pred=y_pred_joint_cont,
        name="Joint RF (continual)",
        save_dir=results_save_root,
        file_name="moderate_joint_continual.png",
    )
    evaluate(
        y_true=labels,
        y_pred=y_pred_comb_cont,
        name=f"Combined RF (continual, α={alpha})",
        save_dir=results_save_root,
        file_name="moderate_combined_continual.png",
    )

    # ---- Static ----
    evaluate(
        y_true=labels,
        y_pred=y_pred_ind_stat,
        name="Individual RF (static)",
        save_dir=results_save_root,
        file_name="moderate_individual_static.png",
    )
    evaluate(
        y_true=labels,
        y_pred=y_pred_joint_stat,
        name="Joint RF (static)",
        save_dir=results_save_root,
        file_name="moderate_joint_static.png",
    )
    evaluate(
        y_true=labels,
        y_pred=y_pred_comb_stat,
        name=f"Combined RF (static, α={alpha})",
        save_dir=results_save_root,
        file_name="moderate_combined_static.png",
    )


# ===============================================================
# 4. Continual Learning Core
# ===============================================================


def train_continual(
    model,
    model_name: str,
    dataset_name: str,
    attack_name: str,
    bank_manager: BankManager,
    target_class: int,
    batch_size: int,
    n_last_layers: int,
    original_dataset,
    device,
) -> BankManager:

    print(
        f"\n[Continual Training] Target class = {target_class} | "
        f"Model = {model_name} | Dataset = {dataset_name}"
    )

    confident_clean_indices = load_healthy_confident_indices(
        model_name=model_name,
        dataset_name=dataset_name,
    )

    # --------------------------------------------------
    # Build continual stream
    # --------------------------------------------------
    attacks = [Attacks.FLOW_BASED, Attacks.CW, Attacks.APGD, Attacks.PGD, Attacks.IFGSM]
    attacks = [a for a in attacks if a != attack_name]

    ADV_REPEATS = 2
    CLEAN_REPEATS = 2

    taggedDatasets: list[TaggedDataset] = []

    print(
        f"[Stream Build] Attacks = {attacks} | "
        f"ADV_REPEATS={ADV_REPEATS}, CLEAN_REPEATS={CLEAN_REPEATS}"
    )

    for new_attack in tqdm(attacks, desc="[Stream Build] Attacks"):
        for _ in range(CLEAN_REPEATS):
            clean_train_set = load_augmented_clean_samples(
                target_class=target_class,
                original_dataset=original_dataset,
                confident_clean_indices=confident_clean_indices,
                model_name=model_name,
                partition=PartitionNames.TRAIN,
                model=model,
                aug_ctrl=aug_ctrl,
                device=device,
            )

            # clean_train_set = load_confident_clean_samples(
            #     target_class=target_class,
            #     original_dataset=original_dataset,
            #     confident_clean_indices=confident_clean_indices,
            #     model_name=model_name,
            #     partition=PartitionNames.TRAIN
            # )
            taggedDatasets.append(TaggedDataset(clean_train_set, False))
            del clean_train_set
            release_memory()
    
        for _ in range(ADV_REPEATS):
            adv_train_set = load_augmented_adversarial_samples(
                attack_name=new_attack,
                target_class=target_class,
                model_name=model_name,
                dataset_name=dataset_name,
                partition=PartitionNames.TRAIN,
                model=model,
                aug_ctrl=aug_ctrl,
                device=device,
                verbose=False,
            )
            taggedDatasets.append(TaggedDataset(adv_train_set, True))
            del adv_train_set
            release_memory()



    print(
        f"[Stream Build] Total tagged datasets = {len(taggedDatasets)} "
        f"(adv={len(attacks) * ADV_REPEATS}, "
        f"clean={len(attacks) * CLEAN_REPEATS})"
    )

    # --------------------------------------------------
    # DataLoader
    # --------------------------------------------------
    train_stream = ConcatDataset(taggedDatasets)
    train_loader = DataLoader(
        train_stream,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=safe_collate,
    )

    print(
        f"[Training] Total batches = {len(train_loader)} | "
        f"Batch size = {batch_size}"
    )

    # --------------------------------------------------
    # Continual update loop
    # --------------------------------------------------

    with torch.no_grad():
        model.eval()
        extractor = ActivationExtractor(model, n_last_layers=n_last_layers)
        pbar = tqdm(
            train_loader,
            desc="[Continual Update] Processing batches",
            unit="batch",
            dynamic_ncols=True,
        )

        for step, batch in enumerate(pbar, start=1):
            train_images, _, is_adv = batch
            train_images = train_images.to(device)

            extractor.reset()
            _ = model(train_images)

            batch_acts = [
                torch.cat([act[b].flatten().cpu() for act in extractor.activations])
                for b in range(train_images.size(0))
            ]
            batch_mat = torch.stack(batch_acts)
            max_bank_is_reached = bank_manager.continual_step(
                test_matrix=batch_mat,
                true_is_adv=is_adv.cpu().numpy(),
                verbose=True,
            )

            # ---- lightweight live stats every N batches ----
            if step % 20 == 0:
                pbar.set_postfix(
                    {
                        "banks": len(bank_manager.banks),
                        "buf_clean": len(bank_manager.buffer_clean),
                        "buf_adv": len(bank_manager.buffer_adv),
                    }
                )
            if max_bank_is_reached:
                break
    extractor.remove_hooks()
    del extractor
    release_memory()

    print(
        f"[Continual Training Done] Final banks={len(bank_manager.banks)} | "
        f"Replay clean={len(bank_manager.replay_clean)} | "
        f"Replay adv={len(bank_manager.replay_adv)}"
    )

    return bank_manager
