import numpy as np
import torch


class WindowReadout:
    size = 16

    def __init__(self, runtime, path, readout_digest):
        import onnxruntime as ort

        self.width = runtime.model.cfg.width
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.engine = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if (
            self.engine.get_modelmeta().custom_metadata_map.get("readout")
            != readout_digest
        ):
            raise ValueError("Window graph belongs to another calibration")
        weights = {
            f"{layer}.{name}": tensor.detach().numpy()
            for layer in ("pool", "head", "listener")
            for name, tensor in getattr(runtime.model, layer).named_parameters()
        }
        inputs = {p.name: p.shape for p in self.engine.get_inputs()}
        if (
            inputs.pop("hidden", None) != [1, self.size, self.width]
            or inputs.pop("valid", None) != [1, self.size]
            or inputs != {k: list(v.shape) for k, v in weights.items()}
            or [p.name for p in self.engine.get_outputs()] != ["probabilities"]
        ):
            raise ValueError("Unexpected window graph interface")
        self.weights = weights
        self.describe = runtime.describe

    def predict(self, hidden):
        steps = hidden.shape[1]
        if hidden.shape != (1, steps, self.width) or not 1 <= steps <= self.size:
            raise ValueError("Expected a completed tone window")
        if steps == self.size:
            x = hidden.numpy()
        else:
            x = np.zeros((1, self.size, self.width), dtype=np.float32)
            x[:, :steps] = hidden.numpy()
        valid = np.arange(self.size)[None] < steps
        (probs,) = self.engine.run(None, dict(self.weights, hidden=x, valid=valid))
        return self.describe(torch.from_numpy(probs[0]))
