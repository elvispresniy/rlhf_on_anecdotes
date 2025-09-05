
import torch
import numpy as np

class Memory:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.reset()

    def reset(self):
        self.memory = {
            "states": [],
            "next_states": [],
            "actions": [],
            "rewards": [],
            "dones": [],
            "log_probs": [],
            "entropy": [],
        }

    def sample(self):
        return {
            "states": torch.tensor(np.stack(self.memory['states']), dtype=torch.float32, device=self.device),
            "next_states": torch.tensor(np.stack(self.memory['next_states']), dtype=torch.float32, device=self.device),
            "actions": torch.tensor(self.memory['actions'], dtype=torch.int32, device=self.device),
            "rewards": torch.tensor(self.memory['rewards'], dtype=torch.float32, device=self.device),
            "dones": torch.tensor(self.memory['dones'], dtype=torch.int8, device=self.device),
            "log_probs": torch.stack(self.memory['log_probs']),
            "entropy": torch.stack(self.memory['entropy']),
        }

    def update(self, **kwargs):
        for k, v in kwargs.items():
            self.memory[k].append(v)
