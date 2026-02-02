import torch
from sklearn.ensemble import RandomForestClassifier
from Detection.IDGeneration import IDGenerator
from Detection.Neurons import Neuron

class Signature:
    def __init__(self, neurons: list[Neuron], indices: list[int] = None):
        self.id = IDGenerator.get_fp_id()
        self.all_neurons = neurons
        self.votingWeight = 1
        self.indices = indices  # Indices of neurons used in this FP
        self.classifier: RandomForestClassifier = None # Supervised classifier (RandomForest)

    def extract_vector(self):
        """
        Returns:
            torch.Tensor: vector of average activations for this signature's neurons.
        """
        return torch.tensor([neuron.average() for neuron in self.all_neurons])

    def size(self):
        """
        Returns:
            int: number of neurons in this signature.
        """
        return len(self.all_neurons)

    def mi_score(self, mi_dict: dict):
        """
        Calculate mean MI score for this FP using a provided MI dictionary.

        Args:
            mi_dict (dict): neuron index -> MI score

        Returns:
            float: mean MI score across neurons in this FP
        """
        if self.indices is None:
            return 0.0
        mi_values = [mi_dict.get(idx, 0.0) for idx in self.indices]
        return sum(mi_values) / len(mi_values) if mi_values else 0.0

    def predict(self, sample_vector: torch.Tensor):
        """
        Predict clean vs adversarial using the trained classifier.

        Args:
            sample_vector (torch.Tensor): full activation vector [D]

        Returns:
            int: predicted label (0=clean, 1=adversarial)
        """
        if self.classifier is None or self.indices is None:
            raise ValueError("Classifier or indices not set for this Signature.")
        input_vec = sample_vector[self.indices].cpu().numpy().reshape(1, -1)
        return self.classifier.predict(input_vec)[0]

