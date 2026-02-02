#!/usr/bin/env python
import subprocess
import sys
from datetime import datetime
from Constants import Attacks, Models, Datasets
from Utils import release_memory
from Constants import New_VERSION
import matplotlib

matplotlib.use("Agg")  # non-interactive backend


# ---------- Helper function ----------
def run_stage(script: str, model_name: str, dataset_name: str, attack_name: str):
    """Run a single script with given arguments and print progress."""
    start_time = datetime.now()
    print(
        f"\n=== [{start_time.strftime('%H:%M:%S')}] Running {script} ({attack_name}) ==="
    )
    cmd = [
        sys.executable,
        script,
        "--model_name",
        model_name,
        "--dataset_name",
        dataset_name,
        "--attack_name",
        attack_name,
    ]
    result = subprocess.run(cmd)
    end_time = datetime.now()
    print(
        f"=== Finished {script} ({attack_name}) | Duration: {end_time - start_time} ===\n"
    )
    if result.returncode != 0:
        print(f"⚠️ {script} failed for {attack_name} (return code {result.returncode})")
        sys.exit(result.returncode)


def main():
    if New_VERSION:
        print("Running the new version of project")
    else:
        print("Running the paper version of project")

    attack_list = [
        Attacks.IFGSM,
        Attacks.PGD,
        Attacks.APGD,  # New
        Attacks.CW,  # New
        Attacks.FLOW_BASED,  # New
    ]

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

    script_list = [
        "attack.py",
        "train.py",
        "test_static.py",
        # "test_continual.py",  # New
    ]

    # ---------- Loop through attacks ----------
    for attack_name in attack_list:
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

                for script in script_list:
                    print(f"\n===============================")
                    print(
                        f"🚀 Starting full pipeline for {attack_name.upper()} | {model_name.upper()} | {dataset_name.upper()}..."
                    )
                    print(f"===============================\n")
                    run_stage(
                        script=script,
                        model_name=model_name,
                        dataset_name=dataset_name,
                        attack_name=attack_name,
                    )
                    release_memory()

                    print(
                        f"Completed {attack_name.upper()} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                    )
                    print(
                        "--------------------------------------------------------------"
                    )

    print("\nAll attacks completed successfully!")


# ---------- Main ----------
if __name__ == "__main__":
    main()
