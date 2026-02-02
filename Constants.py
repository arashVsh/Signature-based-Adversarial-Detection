New_VERSION = True


class Datasets:
    IMAGE_NET = "imagenet"
    CIFAR_10 = "cifar_10"
    CIFAR_100 = "cifar_100"
    SVHN = "svhn"

    @staticmethod
    def validate(dataset_name: str):
        if dataset_name.lower() not in [
            Datasets.IMAGE_NET,
            Datasets.CIFAR_10,
            Datasets.CIFAR_100,
            Datasets.SVHN
        ]:
            raise ValueError(f"Unsupported dataset: {dataset_name}")


class Models:
    INCEPTION_V3 = "inception_v3"
    VIT = "vit"
    RESNET18_CIFAR = "resnet18_cifar"
    REP_VGG_A2 = "repvgg_a2"
    RESNET18_SVHN = "resnet18_svhn"
    WIDERESNET50_SVHN = "wideresnet50_svhn"

    @staticmethod
    def validate(model_name: str):
        if model_name.lower() not in [
            Models.INCEPTION_V3,
            Models.VIT,
            Models.RESNET18_CIFAR,
            Models.REP_VGG_A2,
            Models.RESNET18_SVHN,
            Models.WIDERESNET50_SVHN
        ]:
            raise ValueError(f"Unsupported model: {model_name}")


class Attacks:
    IFGSM = "ifgsm"
    PGD = "pgd"
    CW = "cw"
    FLOW_BASED = "flowbased"
    APGD = "apgd"

    @staticmethod
    def validate(attack_name: str):
        if attack_name.lower() not in [
            Attacks.IFGSM,
            Attacks.PGD,
            Attacks.CW,
            Attacks.FLOW_BASED,
            Attacks.APGD,
        ]:
            raise ValueError(f"Unsupported attack: {attack_name}")


class PartitionNames:
    TRAIN = "train"
    VALIDATION = "val"
    TEST = "test"

    @staticmethod
    def validate(partition: str):
        if partition.lower() not in [
            PartitionNames.TRAIN,
            PartitionNames.VALIDATION,
            PartitionNames.TEST,
        ]:
            raise ValueError(f"Unsupported partition: {partition}")


class Paths:
    @staticmethod
    def get_clean_images_path(model_name: str, dataset_name: str):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        return f"../A_FP_Data_2/Clean_Confident_Indices/{model_name.upper()}/{dataset_name.upper()}/all_confident_indices.pt"

    @staticmethod
    def get_adv_images_path(model_name: str, dataset_name: str, attack_name: str):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        Attacks.validate(attack_name=attack_name)
        return f"../A_FP_Data_2/Adversarial_Datasets/{model_name.upper()}/{dataset_name.upper()}/{attack_name.upper()}"

    @staticmethod
    def get_banks_path(model_name: str, dataset_name: str, attack_name: str):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        Attacks.validate(attack_name=attack_name)
        if New_VERSION:
            return f"../A_FP_Data_2/MyIdea/Banks/{model_name.upper()}/{dataset_name.upper()}/{attack_name.upper()}"
        return f"../A_FP_Data_2/Original/Banks/{model_name.upper()}/{dataset_name.upper()}/{attack_name.upper()}"

    @staticmethod
    def get_bankManagers_path(model_name: str, dataset_name: str, attack_name: str):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        Attacks.validate(attack_name=attack_name)
        return f"../A_FP_Data_2/MyIdea/BankManagers/{model_name.upper()}/{dataset_name.upper()}/{attack_name.upper()}"

    @staticmethod
    def get_mi_folder(dataset_name: str, attack_name: str, model_name: str):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        Attacks.validate(attack_name=attack_name)
        return f"../A_FP_Data_2/MyIdea/MI/{dataset_name.upper()}_{model_name.upper()}_{attack_name.upper()}/"

    @staticmethod
    def get_continual_on_original_results_path(
        model_name: str, dataset_name: str, attack_name: str
    ):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        Attacks.validate(attack_name=attack_name)
        return f"./Results/MyIdea/Continual_bank_on_original_data/{model_name.upper()}/{dataset_name.upper()}/{attack_name.upper()}"

    @staticmethod
    def get_continual_on_continual_results_path(
        dataset_name: str, attack_name: str, model_name: str
    ):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        Attacks.validate(attack_name=attack_name)
        return f"./Results/MyIdea/ContinualAndStatic_bank_on_continual_data/{model_name.upper()}/{dataset_name.upper()}/{attack_name.upper()}"

    @staticmethod
    def get_static_on_static_results_path(
        dataset_name: str, attack_name: str, model_name: str
    ):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        Attacks.validate(attack_name=attack_name)
        if New_VERSION:
            return f"./Results/MyIdea/Static_bank_on_static_data/{dataset_name.upper()}_{model_name.upper()}_{attack_name.upper()}/"
        return f"./Results/Original/Static_bank_on_static_data/{dataset_name.upper()}_{model_name.upper()}_{attack_name.upper()}/"

    @staticmethod
    def get_original_dataset_path(dataset_name: str):
        Datasets.validate(dataset_name=dataset_name)
        return f"../A_FP_Data_2/Original_Datasets/{dataset_name.upper()}"

    @staticmethod
    def get_index_mapping_path(dataset_name: str):
        Datasets.validate(dataset_name=dataset_name)
        return f"../A_FP_Data_2/Index_Mappings/{dataset_name.upper()}.pt"

    @staticmethod
    def get_confident_index_path(model_name: str, dataset_name: str):
        Models.validate(model_name=model_name)
        Datasets.validate(dataset_name=dataset_name)
        return f"../A_FP_Data_2/All_Confident_Indices/{model_name.upper()}/{dataset_name.upper()}.pt"


class EvaluationModes:
    STATIC_REGULAR = "static_regular"
    STATIC_NEW = "static_new"
    CONTINUAL = "continual"


PARTITIONS = {
    PartitionNames.TRAIN: 400,
    PartitionNames.TEST: 100,
    PartitionNames.VALIDATION: 0,
}
