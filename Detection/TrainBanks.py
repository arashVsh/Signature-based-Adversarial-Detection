import torch
import gc
from Detection.Bank import Bank
from Utils import (
    load_confident_clean_samples,
    load_healthy_confident_indices,
    load_adversarial_samples,
    folder_and_files_exist,
)
from CustomDataset import MyCustomDataset
from Constants import Paths, PartitionNames
from Detection.MutualInfoCalculator import calculate_modelwide_neuron_mi
import os


def train_all_banks(
    model: torch.nn.Module,
    original_dataset,
    num_initial_sigs: int,
    num_candidates_per_iter: int,
    fp_size: int,
    batch_size: int,
    n_last_layers: int,
    num_sampling_iters: int,
    attack_name: str,
    model_name: str,
    dataset_name: str,
    selected_classes: list[int],
    force_training: bool,
    force_mi_calculation: bool,
    device: torch.device,
):

    confident_clean_indices: list[int] = load_healthy_confident_indices(
        model_name=model_name, dataset_name=dataset_name
    )
    for target_class in selected_classes:
        bank_folder = f"{Paths.get_banks_path(model_name=model_name, dataset_name=dataset_name, attack_name=attack_name)}/class_{target_class}/static/"
        if (not force_training) and folder_and_files_exist(
            folder_path=bank_folder, required_files=[]
        ):
            print(
                f"\n************* Skipped class {target_class} as it already has a trained bank folder. *************"
            )
            continue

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

        calculate_modelwide_neuron_mi(
            model=model,
            model_name=model_name,
            dataset_name=dataset_name,
            attack_name=attack_name,
            clean_dataset=clean_train_set,
            adv_dataset=adv_train_set,
            device=device,
            n_last_layers=n_last_layers,
            batch_size=batch_size // 4,
            target_class=target_class,
            force_mi_calculation=force_mi_calculation,
        )

        mi_folder = Paths.get_mi_folder(
            model_name=model_name, dataset_name=dataset_name, attack_name=attack_name
        )
        os.makedirs(mi_folder, exist_ok=True)
        save_filename = f"{target_class}.pkl"
        mi_file_path = os.path.join(mi_folder, save_filename)

        bank = Bank(device=device)
        bank.create_and_train_single_bank(
            model=model,
            clean_train_set=clean_train_set,
            adv_train_set=adv_train_set,
            num_initial_sigs=num_initial_sigs,
            num_sigs_per_iter=num_candidates_per_iter,
            fp_size=fp_size,
            target_class=target_class,
            batch_size=batch_size,
            num_sampling_iters=num_sampling_iters,
            n_last_layers=n_last_layers,
            mi_file_path=mi_file_path,
            device=device,
        )

        bank.save(path=bank_folder)
        print(
            f"✅ Saved a bank to path {bank_folder} with {len(bank.signatures)} signatures and {bank.count_unique_neurons()} unique neurons out of {bank.count_all_neurons()} neurons in total."
        )
        del adv_train_set, clean_train_set, bank
        gc.collect()  # first: free unreferenced tensors
        torch.cuda.empty_cache()  # then: release that memory from GPU
