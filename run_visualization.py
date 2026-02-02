from Constants import Models, Datasets, Attacks
from Utils import get_device, plot_clean_and_adversarial_samples

if __name__ == "__main__":
    device = get_device()

    plot_clean_and_adversarial_samples(
        model_name=Models.INCEPTION_V3,
        dataset_name=Datasets.IMAGE_NET,
        attack_name=Attacks.CW,
        target_class=25,
        device=device,
        save_path="clean_vs_adversarial.png",
    )
