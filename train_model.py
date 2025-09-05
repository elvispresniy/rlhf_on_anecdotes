# %%

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from tqdm import tqdm

import torch
import json

from reward_model import RewardModel

# %%

BATCH_SIZE = 8
EPOCHS = 100
SUB_EPOCHS = 8
LEARNING_RATE_MODEL = 4e-5
LEARNING_RATE_CRITIC = 4e-5
CLIP = 0.1
LAMBDA = 0.95
BETA = 0.05

# %%

with open('random_words.json', 'r', encoding = 'utf-8') as file:
    random_start = json.load(file)

# %%

tokenizer_model = AutoTokenizer.from_pretrained('../rugpt3_finetuned_tokenizer3')
model = AutoModelForCausalLM.from_pretrained('../rugpt3_finetuned3').to('cuda')
model_sft = AutoModelForCausalLM.from_pretrained('../rugpt3_finetuned3').to('cuda')

tokenizer_reward = AutoTokenizer.from_pretrained('rubert_reward_tokenizer')
model_reward : RewardModel = torch.load('rubert_reward', weights_only = False).to('cuda')
model_critic : RewardModel = torch.load('rubert_reward', weights_only = False).to('cuda')

# %%

generator = pipeline(
    'text-generation',
    model = model,
    tokenizer = tokenizer_model,
)

def make_jokes(start):
    return [x[0]['generated_text'] for x in generator(
            start,
            do_sample = True,
            temperature = 0.4,
            top_p = 0.9,
            repetition_penalty = 1.1,
            eos_token_id = tokenizer_model.eos_token_id
        )]

# %%

model.train()
model_reward.eval()
model_sft.eval()

optimizer_model = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE_MODEL)
optimizer_critic = torch.optim.Adam(model_critic.parameters(), lr = LEARNING_RATE_CRITIC)

# %%

progress = tqdm(range(EPOCHS))

for epoch in progress:
    rnd = torch.randint(0, len(random_start), (BATCH_SIZE, ))
    with torch.no_grad():
        jokes = make_jokes([random_start[word] for word in rnd])
        jokes_tokenized_reward = tokenizer_reward(jokes,
            truncation = True,
            padding = 'max_length',
            max_length = 64,
            return_tensors = 'pt'
        ).to('cuda')

        feedback_rewards = model_reward(**jokes_tokenized_reward)

        model_critic.eval()
        values = model_critic(**jokes_tokenized_reward)

        jokes_tokenized_model = tokenizer_model(jokes,
                truncation = True,
                padding = 'max_length',
                max_length = 64,
                return_tensors = 'pt'
            ).to('cuda')
        jokes_ids = jokes_tokenized_model['input_ids'][:, 1:].unsqueeze(-1)

        policy_sft = model_sft(**jokes_tokenized_model).logits.log_softmax(-1)
        policy_sft = torch.gather(policy_sft[:, :-1], -1, jokes_ids).squeeze()

        mask = (jokes_ids != 0).squeeze()

    for subepoch in range(SUB_EPOCHS):
        policy = model(**jokes_tokenized_model).logits.log_softmax(-1)
        policy = torch.gather(policy[:, :-1], -1, jokes_ids).squeeze()

        if subepoch == 0:
            old_policy = policy.detach()

        # GAE
        rewards = feedback_rewards - BETA * ((policy - policy_sft) * mask).mean(dim = 1)

        last_advantages = rewards - values
        advantages = torch.outer(last_advantages, (LAMBDA ** torch.arange(policy.shape[-1] - 1, -1, -1, device = 'cuda')))

        # PPO
        ratios = torch.exp(policy - old_policy)
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1 - CLIP, 1 + CLIP) * advantages
        ACTOR_LOSS = -(torch.min(surr1, surr2)).mean()

        model_critic.train()
        values = model_critic(**jokes_tokenized_reward)
        loss = torch.pow(values - rewards, 2).mean()
        optimizer_critic.zero_grad()
        loss.backward()
        optimizer_critic.step()

    progress.set_description('Reward: %.3f' % (feedback_rewards.mean()))

# %%

model.save_pretrained('rugpt3_finetuned_rlhf')

# %%
