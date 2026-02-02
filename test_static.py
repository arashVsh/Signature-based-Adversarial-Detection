from Constants import Paths, EvaluationModes, Datasets, Models, New_VERSION
from Utils import (
    load_pretrained_model,
    load_original_dataset,
    get_device,
    select_random_classes,
    folder_and_files_exist,
)
from Detection.LoadBanks import load_all_banks
from Detection.Bank import Bank


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--attack_name", type=str, required=True)
    args = parser.parse_args()

    force_inference = True
    MODEL_NAME = args.model_name
    DATASET_NAME = args.dataset_name
    ATTACK_NAME = args.attack_name

    static_save_path = Paths.get_static_on_static_results_path(
        dataset_name=DATASET_NAME, model_name=MODEL_NAME, attack_name=ATTACK_NAME
    )
    if New_VERSION:
        required_files = ["individual.png", "combined.png", "joint.png"]
    else:
        required_files = ["neural_fp.png"]
    if (not force_inference) and folder_and_files_exist(
        folder_path=static_save_path, required_files=required_files
    ):
        print(f"The results already exist in {static_save_path}")
        return

    device = get_device()

    if DATASET_NAME == Datasets.IMAGE_NET:
        batch_size = 64
    else:
        batch_size = 128

    model = load_pretrained_model(
        model_name=MODEL_NAME,
        display_model_layers=False,
        device=device,
    )

    original_dataset = load_original_dataset(
        dataset_name=DATASET_NAME, model_name=MODEL_NAME
    )

    # The banks for the classes not listed in this list will not be loaded or used during inference
    acceptable_classes: list[int] = select_random_classes(dataset_name=DATASET_NAME)
    # acceptable_classes = acceptable_classes[:1]

    bank_path: str = Paths.get_banks_path(
        attack_name=ATTACK_NAME, model_name=MODEL_NAME, dataset_name=DATASET_NAME
    )
    all_banks: dict[int, Bank] = load_all_banks(
        father_folder_path=bank_path,
        target_classes=acceptable_classes,
        device=device,
        mode=EvaluationModes.STATIC_REGULAR,
    )
    print("Classes:", all_banks.keys())
    if New_VERSION:
        from Detection.InferenceStatic import inference_static

        if MODEL_NAME in [Models.RESNET18_SVHN, Models.WIDERESNET50_SVHN]:
            n_last_layers = 5
        else:
            n_last_layers = 8
        n_used_individual_RFs = 25
        n_used_joint_RFs = 5
        alpha = 0.5
        inference_static(
            model=model,
            model_name=MODEL_NAME,
            dataset_name=DATASET_NAME,
            attack_name=ATTACK_NAME,
            all_banks=all_banks,
            batch_size=batch_size,
            n_last_layers=n_last_layers,
            n_used_individual_RFs=n_used_individual_RFs,
            n_used_joint_RFs=n_used_joint_RFs,
            acceptable_classes=acceptable_classes,
            original_dataset=original_dataset,
            static_save_path=static_save_path,
            alpha=alpha,
            device=device,
        )
    else:
        from Detection.OldInferenceStatic import inference_static_paper

        n_last_layers = 5
        inference_static_paper(
            model=model,
            model_name=MODEL_NAME,
            dataset_name=DATASET_NAME,
            attack_name=ATTACK_NAME,
            all_banks=all_banks,
            batch_size=batch_size,
            n_last_layers=n_last_layers,
            acceptable_classes=acceptable_classes,
            k_signatures=25,  # paper default
            original_dataset=original_dataset,
            static_save_path=static_save_path,
            device=device,
        )


if __name__ == "__main__":
    main()
