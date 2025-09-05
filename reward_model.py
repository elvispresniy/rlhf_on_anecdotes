import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM

class RewardModel(nn.Module):
    def __init__(self, model_name : str):
        super().__init__()

        self.base = AutoModelForMaskedLM.from_pretrained(
            model_name,
            device_map = 'auto',
            torch_dtype = 'auto'
        ).bert

        self.dropout = nn.Dropout(0.1)

        embeddings_size = self.base.config.hidden_size
        self.Wk = nn.Linear(embeddings_size, embeddings_size)
        self.query = nn.Parameter(torch.randn(embeddings_size))
        self.Wv = nn.Linear(embeddings_size, 1)
        self.scale = embeddings_size ** 0.5

    def forward(self, **kwargs):
        x = self.base(**kwargs).last_hidden_state
        x = self.dropout(x)
        keys = self.Wk(x)
        values = self.Wv(x).squeeze(-1)
        weights = (torch.matmul(keys, self.query) / self.scale).softmax(-1)
        return torch.sum(weights * values, dim = -1)
