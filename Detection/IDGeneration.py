class IDGenerator:
    neuron_id = 1
    signature_id = 1

    @staticmethod
    def get_neuron_id():
        nid = f"n_{IDGenerator.neuron_id}"
        IDGenerator.neuron_id += 1
        return nid

    @staticmethod
    def get_fp_id():
        fid = f"fp_{IDGenerator.signature_id}"
        IDGenerator.signature_id += 1
        return fid
