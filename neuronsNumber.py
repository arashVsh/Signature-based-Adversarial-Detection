import torch
from Detection.ActivationExtractors import ActivationExtractor
from Utils import load_pretrained_model
from Constants import Models


def count_neurons_last_layers(model, n_last_layers, input_shape, device):
    """
    Returns total number of neurons in the last n layers.
    """
    model = model.to(device)
    model.eval()

    extractor = ActivationExtractor(model, n_last_layers=n_last_layers)

    # dummy input
    x = torch.randn(1, *input_shape).to(device)

    with torch.no_grad():
        extractor.reset()
        _ = model(x)

    total_neurons = 0
    per_layer_counts = []

    for act in extractor.activations:
        num = act.numel()
        per_layer_counts.append(num)
        total_neurons += num

    extractor.remove_hooks()

    return total_neurons, per_layer_counts



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Example input shapes
cifar_shape = (3, 32, 32)
imagenet_shape = (3, 299, 299)   # for Inception-V3
vit_shape = (3, 224, 224)

# Example: ResNet18 CIFAR-10
model = load_pretrained_model(Models.RESNET18_CIFAR, False, device)
total, layers = count_neurons_last_layers(model, 8, cifar_shape, device)
print("ResNet18-CIFAR neurons:", total, layers)

# RepVGG-A2 CIFAR-100
model = load_pretrained_model(Models.REP_VGG_A2, False, device)
total, layers = count_neurons_last_layers(model, 8, cifar_shape, device)
print("RepVGG-A2 neurons:", total, layers)

# Inception-V3 ImageNet
model = load_pretrained_model(Models.INCEPTION_V3, False, device)
total, layers = count_neurons_last_layers(model, 8, imagenet_shape, device)
print("Inception-V3 neurons:", total, layers)

# ViT-B/16 ImageNet
model = load_pretrained_model(Models.VIT, False, device)
total, layers = count_neurons_last_layers(model, 8, vit_shape, device)
print("ViT neurons:", total, layers)
