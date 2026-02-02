import numpy as np
from Detection.IDGeneration import IDGenerator

class Neuron:
    def __init__(self, layer_name: str):
        self.id = IDGenerator.get_neuron_id()
        self.layer_name = layer_name
        self.activations: list[float] = []

    def add_activation(self, value: float):
        self.activations.append(value)

    def average(self):
        return np.mean(self.activations) if self.activations else 0.0

