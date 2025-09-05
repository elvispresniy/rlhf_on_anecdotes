# %%

from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm

import torch
import json

from reward_model import RewardModel

# %%

batch_size = 4
epochs = 16
learning_rate = 4e-5

# %%

model_name = 'cointegrated/rubert-tiny2'

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = RewardModel(model_name).to('cuda')

tokenizer.padding_side = 'right'

optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)

# %%

# sum(p.numel() for p in model.parameters() if p.requires_grad)

# %%

with open('dataset.json', 'r', encoding = 'utf-8') as file:
    data = json.load(file)

print('Dataset size', len(data))

def tokenize(x : str):
    dct = tokenizer(
            x,
            truncation = True,
            padding = 'max_length',
            max_length = 128,
            return_tensors = 'pt')
    for key in dct:
        dct[key] = dct[key].squeeze()
    return dct

def prepare_data(x : tuple):
    return {
        'tokens_A' : tokenize(x['answer_A']),
        'tokens_B' : tokenize(x['answer_B']),
        'label' : bool(x['label']),
        }

prepared_data = list(prepare_data(x) for x in data)
del data
train_dataloader = DataLoader(prepared_data, batch_size = batch_size, shuffle = True)

# %%

model.train()

for epoch in range(epochs):
    progress = tqdm(train_dataloader)
    for batch in progress:
        tokens_A = batch['tokens_A'].to('cuda')
        tokens_B = batch['tokens_B'].to('cuda')
        labels = batch['label'].to('cuda')

        outputs_A = model(**tokens_A)
        outputs_B = model(**tokens_B)

        increase = torch.where(labels, outputs_B, outputs_A)
        decrease = torch.where(labels, outputs_A, outputs_B)

        loss = -(torch.log(torch.sigmoid(increase - decrease))).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        progress.set_description('Loss: %.3f' % (loss.detach().cpu().item()))

# %%

torch.save(model, 'rubert_reward')
tokenizer.save_pretrained('rubert_reward_tokenizer')

# %%
