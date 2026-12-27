import torch


class OverlapEncoder:
    step = 32
    prior = 16

    def __init__(self, model):
        self.model = model
        self.offset = 0
        self.state = None
        self.warm = None

    @torch.inference_mode()
    def encode(self, x):
        if x.ndim != 3 or x.size(0) != 1 or not x.size(1) or x.size(1) % 4:
            raise ValueError("Expected one conversation with complete ticks")
        blocks = []
        while x.size(1):
            size = min(4 * (self.step - self.offset), x.size(1))
            frames, x = x[:, :size], x[:, size:]
            hidden, self.state = self.model.encode(frames, self.state)
            blocks.append(hidden)
            start = 4 * max(0, self.step - self.prior - self.offset)
            if start < size:
                _, self.warm = self.model.encode(frames[:, start:], self.warm)
            self.offset += size // 4
            if self.offset == self.step:
                self.state, self.warm = self.warm, None
                self.offset = 0
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks, 1)
