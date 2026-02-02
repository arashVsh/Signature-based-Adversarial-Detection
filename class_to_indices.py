import torch
from tqdm import tqdm
from Utils import load_original_dataset
from collections import defaultdict
from Constants import Datasets


def index_valid_samples(dataset):
    class_to_indices = defaultdict(list)
    print("🔎 Indexing dataset by class...")
    for idx in tqdm(range(len(dataset)), desc="Indexing dataset"):
        try:
            _, label = dataset[idx]
            class_to_indices[label].append(idx)
        except:
            continue  # skip corrupted
    return class_to_indices


def main():
    dataset_name = Datasets.IMAGE_NET
    dataset = load_original_dataset(dataset_name=dataset_name)
    class_to_indices = index_valid_samples(dataset)
    torch.save(class_to_indices, "class_to_indices.pt")
    print("✅ Saved class_to_indices to class_to_indices.pt")


if __name__ == "__main__":
    main()
