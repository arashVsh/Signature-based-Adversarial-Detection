import torch
import gc
from Detection.OldBank import PaperBank
from Detection.ActivationExtractors import ActivationExtractor
from Utils import (
    load_confident_clean_samples,
    load_healthy_confident_indices,
    load_adversarial_samples,
    folder_and_files_exist,
)
from CustomDataset import MyCustomDataset
from Constants import Paths, PartitionNames


def train_all_banks_paper(
    model: torch.nn.Module,
    original_dataset,
    fp_size: int,
    batch_size: int,
    n_last_layers: int,
    attack_name: str,
    model_name: str,
    dataset_name: str,
    selected_classes: list[int],
    device: torch.device,
):

    force_training = False
    confident_clean_indices = load_healthy_confident_indices(
        model_name=model_name,
        dataset_name=dataset_name,
    )

    for target_class in selected_classes:
        bank_folder = f"{Paths.get_banks_path(model_name=model_name, dataset_name=dataset_name, attack_name=attack_name)}/class_{target_class}/static/"

        if (not force_training) and folder_and_files_exist(bank_folder, []):
            print(f"⏭️  Skipping class {target_class}, bank already exists.")
            continue

        # --------------------------------------------------
        # Load datasets
        # --------------------------------------------------
        adv_train_set: MyCustomDataset = load_adversarial_samples(
            attack_name=attack_name,
            target_class=target_class,
            model_name=model_name,
            dataset_name=dataset_name,
            partition=PartitionNames.TRAIN,
        )

        clean_train_set: MyCustomDataset = load_confident_clean_samples(
            target_class=target_class,
            original_dataset=original_dataset,
            confident_clean_indices=confident_clean_indices,
            model_name=model_name,
            partition=PartitionNames.TRAIN,
        )

        # --------------------------------------------------
        # Extract activations
        # --------------------------------------------------
        extractor = ActivationExtractor(model, n_last_layers=n_last_layers)

        try:
            clean_acts_dict = extractor.extract(
                clean_train_set,
                device=device,
                batch_size=batch_size,
                desc=f"[Class {target_class}] clean activations",
            )

            adv_acts_dict = extractor.extract(
                adv_train_set,
                device=device,
                batch_size=batch_size,
                desc=f"[Class {target_class}] adversarial activations",
            )
        finally:
            extractor.remove_hooks()

        clean_acts = torch.stack(clean_acts_dict[target_class])  # [Nc, N]
        adv_acts = torch.stack(adv_acts_dict[target_class])      # [Na, N]

        # --------------------------------------------------
        # Train Neural Signature bank (paper version)
        # --------------------------------------------------
        paperBank = PaperBank(device=device)

        paperBank.train(
            clean_activations=clean_acts,
            adv_activations=adv_acts,
            fp_size=fp_size,
        )

        # --------------------------------------------------
        # Save
        # --------------------------------------------------
        paperBank.save(bank_folder)

        print(
            f"✅ Class {target_class}: "
            f"{len(paperBank.signatures)} signatures, "
            f"{paperBank.count_unique_neurons()} unique neurons"
        )

        del adv_train_set, clean_train_set, paperBank
        gc.collect()
        torch.cuda.empty_cache()
