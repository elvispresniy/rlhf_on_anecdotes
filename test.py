# %%

from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch

# %%

model_name = 'cointegrated/rubert-tiny2'

model = AutoModelForMaskedLM.from_pretrained(
    model_name,
    device_map = 'cpu',
    torch_dtype = 'auto',
    output_attentions = False,
    output_hidden_states = True
)
model.lm_head = None

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.padding_side = 'right'

# %%

tokens = tokenizer('привяо', truncation = True, padding = 'max_length', max_length = 128, return_tensors = 'pt')

# %%

model.bert(**tokens)['last_hidden_state'].shape

# %%

tokens['input_ids'].shape

# %%
