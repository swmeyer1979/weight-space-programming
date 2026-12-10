"""Forward pass for the 400 -> 32 -> 32 -> 6 tanh MLP."""
import numpy as np


class MLP:
    def __init__(self, path):
        z = np.load(path)
        self.W1, self.b1 = z["W1"], z["b1"]
        self.W2, self.b2 = z["W2"], z["b2"]
        self.W3, self.b3 = z["W3"], z["b3"]

    def logits(self, state):
        x = state.reshape(-1).astype(np.float64)
        h1 = np.tanh(self.W1 @ x + self.b1)
        h2 = np.tanh(self.W2 @ h1 + self.b2)
        return self.W3 @ h2 + self.b3

    def act(self, state):
        return int(np.argmax(self.logits(state)))
