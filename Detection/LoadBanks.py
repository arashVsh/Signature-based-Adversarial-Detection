import torch
from tqdm import tqdm
import os
from Detection.Bank import Bank
from Detection.OldBank import PaperBank
from Constants import EvaluationModes
from Constants import New_VERSION


def load_all_banks(
    father_folder_path: str,
    target_classes: list[int],
    device: torch.device,
    mode: str,
) -> dict[int, Bank | PaperBank]:
    
    if New_VERSION:
        all_banks: dict[int, Bank] = {}
    else:
        all_banks: dict[int, PaperBank] = {}
    all_bank_paths: list[str] = os.listdir(father_folder_path)
    print(f"Loaded banks from {father_folder_path}")

    for bank_folder in tqdm(all_bank_paths, desc="📦 Loading FPBPs"):
        if not bank_folder.startswith("class_"):
            continue
        try:
            target_class = int(bank_folder.split("_")[1])
        except (IndexError, ValueError):
            continue  # Skip malformed folder names
        if target_class in target_classes:
            if mode == EvaluationModes.CONTINUAL:
                target_bank_path = f"{father_folder_path}/{bank_folder}/continual"
            else:
                target_bank_path = f"{father_folder_path}/{bank_folder}/static"
            try:
                if New_VERSION:
                    bank = Bank(device=device)
                    bank.load(path=target_bank_path)
                    all_banks[target_class] = bank
                else:
                    paperBank = PaperBank(device=device)
                    paperBank.load(path=target_bank_path)
                    all_banks[target_class] = paperBank

            except Exception as e:
                print(f"❌ Failed to load FPBP from {target_bank_path}: {e}")
                return None

    print(f"✅ Loaded {len(all_banks)} FPBP objects from {father_folder_path}")
    return all_banks
