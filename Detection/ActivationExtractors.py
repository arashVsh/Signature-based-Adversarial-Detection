import torch
from torch.utils.data import DataLoader
from collections import defaultdict
from typing import List
from torch.nn import Module
from tqdm import tqdm
from Utils import release_memory


class ActivationExtractor:
    def __init__(
        self, model: torch.nn.Module, n_last_layers: int, params_threshold: int = 1000
    ):
        self.model = model
        self.n_last_layers = n_last_layers
        self.params_threshold = params_threshold
        self.activations: List[torch.Tensor] = []
        self.handles: List = []
        self._register_hooks()

    def _hook_fn(self, module: Module, input, output):
        # Some ViT modules return tuples (e.g., (tensor, attn_weights))
        if isinstance(output, tuple):
            output = output[0]  # keep only the main feature tensor
        if isinstance(output, torch.Tensor):
            self.activations.append(output.detach())

    def reset(self):
        self.activations = []

    def _register_hooks(self):
        modules = list(self.model.named_modules())
        significant_modules: list[tuple[str, Module]] = []

        # Iterate in reverse to find last significant layers quickly
        for name, module in reversed(modules):
            param_count = sum(p.numel() for p in module.parameters())
            if param_count > self.params_threshold:
                significant_modules.append((name, module))
                # print(f"Registered layer {name} with {param_count} parameters")
                if len(significant_modules) == self.n_last_layers:
                    break  # Stop once we have the required number

        # Since collected in reverse, reverse back to preserve forward order
        significant_modules.reverse()

        # Register hooks
        for name, layer in significant_modules:
            handle = layer.register_forward_hook(self._hook_fn)
            self.handles.append(handle)

    def extract(
        self,
        dataset: torch.utils.data.Dataset,
        device: torch.device,
        desc: str,
        batch_size: int = 64,
    ):
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        class_to_activations = defaultdict(list)

        for imgs, labels in tqdm(loader, desc=desc):
            self.reset()
            imgs = imgs.to(device)
            labels = labels.to(device)
            with torch.no_grad():
                _ = self.model(imgs)

            # Flatten and concatenate per sample
            batch_size_actual = imgs.size(0)
            combined_acts = []
            for b in range(batch_size_actual):
                per_sample = []
                for act in self.activations:
                    per_sample.append(act[b].flatten().cpu())
                combined_vec = torch.cat(per_sample)
                combined_acts.append(combined_vec)

            for i, label in enumerate(labels):
                class_to_activations[label.item()].append(combined_acts[i])

            del imgs, labels
            release_memory()

        return class_to_activations

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
