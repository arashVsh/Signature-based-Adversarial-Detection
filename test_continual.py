from Detection.LoadBanks import load_all_banks
from Constants import Paths, EvaluationModes, Models
from Utils import (
    load_pretrained_model,
    load_original_dataset,
    load_healthy_confident_indices,
    get_device,
    select_random_classes,
    release_memory,
    folder_and_files_exist,
)
from Detection.Bank import Bank
from Detection.BankManager import BankManager
from Detection.InferenceContinual import (
    train_continual,
    evaluate_continual_on_new_tasks,
    evaluate_continual_on_original_tasks,
)


def main():
    from argparse import ArgumentParser

    p = ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--dataset_name", required=True)
    p.add_argument("--attack_name", required=True)
    args = p.parse_args()

    MODEL_NAME = args.model_name
    DATASET_NAME = args.dataset_name
    ATTACK_NAME = args.attack_name

    device = get_device()
    force_create_new_bankManager = False

    model = load_pretrained_model(
        model_name=MODEL_NAME,
        device=device,
        display_model_layers=False,
    )

    original_dataset = load_original_dataset(
        dataset_name=DATASET_NAME, model_name=MODEL_NAME
    )
    target_classes = select_random_classes(dataset_name=DATASET_NAME)
    # load static bank
    bank_root = Paths.get_banks_path(
        model_name=MODEL_NAME, dataset_name=DATASET_NAME, attack_name=ATTACK_NAME
    )

    # Load static banks first
    banks: dict[int, Bank] = load_all_banks(
        father_folder_path=bank_root,
        target_classes=target_classes,
        device=device,
        mode=EvaluationModes.STATIC_REGULAR,
    )

    bankManagerRootFolder = Paths.get_bankManagers_path(
        model_name=MODEL_NAME, dataset_name=DATASET_NAME, attack_name=ATTACK_NAME
    )
    for target_class in target_classes:
        print(
            f"======================== test_continual: class {target_class} ========================"
        )

        # continual loop
        confident_clean_indices = load_healthy_confident_indices(
            MODEL_NAME, DATASET_NAME
        )
        bank_manager_path = f"{bankManagerRootFolder}/{target_class}"

        if MODEL_NAME in [Models.RESNET18_SVHN, Models.WIDERESNET50_SVHN]:
            n_last_layers = 5
        else:
            n_last_layers = 8
        
        if not force_create_new_bankManager and folder_and_files_exist(
            folder_path=bank_manager_path, required_files=["manager_meta.pkl"]
        ):
            print(f"[BankManager] Loading from {bank_manager_path}")
            bank_manager = BankManager(
                device=device,
                n_used_individual_RFs=25,
                n_used_joint_RFs=5,
                alpha=0.5,
            )
            bank_manager.load(path=bank_manager_path, device=device)

            print(f"BankManager already exists in {bank_manager_path}")
        else:
            print("[BankManager] Training new continual manager")
            bank_manager = BankManager(
                device=device,
                n_used_individual_RFs=25,
                n_used_joint_RFs=5,
                alpha=0.5,
            )
            bank_manager.add_initial_bank(
                banks[target_class]
            )  # continual_bank is your original Bank
            print("Created the bank_manager with one initial bank.")

            bank_manager = train_continual(
                model=model,
                model_name=MODEL_NAME,
                dataset_name=DATASET_NAME,
                attack_name=ATTACK_NAME,
                bank_manager=bank_manager,
                target_class=target_class,
                batch_size=32,
                n_last_layers=n_last_layers,
                original_dataset=original_dataset,
                device=device,
            )

            bank_manager.save(path=bank_manager_path)

        evaluate_continual_on_new_tasks(
            manager=bank_manager,
            model=model,
            model_name=MODEL_NAME,
            dataset_name=DATASET_NAME,
            attack_name=ATTACK_NAME,
            target_class=target_class,
            original_dataset=original_dataset,
            confident_clean_indices=confident_clean_indices,
            batch_size=64,
            n_last_layers=n_last_layers,
            alpha=0.5,
            device=device,
        )

        evaluate_continual_on_original_tasks(
            manager=bank_manager,
            model=model,
            model_name=MODEL_NAME,
            dataset_name=DATASET_NAME,
            attack_name=ATTACK_NAME,
            target_class=target_class,
            original_dataset=original_dataset,
            confident_clean_indices=confident_clean_indices,
            batch_size=64,
            n_last_layers=n_last_layers,
            alpha=0.5,
            device=device,
        )

        del bank_manager
        release_memory()


if __name__ == "__main__":
    main()
