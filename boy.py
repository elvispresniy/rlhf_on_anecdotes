
# %%

import telebot
import re

from telebot import types
from random import choice
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

import json, os
import torch

# %%

with open('censored_words.txt', 'r', encoding = 'utf-8') as file:
    censored_words = set(x[:-1] for x in file.readlines())

def censor(text):
    escaped_words = [re.escape(word) for word in censored_words]
    
    pattern = re.compile(
        r'\b(' + '|'.join(escaped_words) + r')\b',
        flags=re.IGNORECASE | re.UNICODE
    )
    
    censored_text = pattern.sub(lambda m: m.group()[0] + '*' * (len(m.group()) - 2) + m.group()[-1], text)
    return censored_text

# %%

tokenizer = AutoTokenizer.from_pretrained('../rugpt3_finetuned_tokenizer3')
model = AutoModelForCausalLM.from_pretrained('../rugpt3_finetuned3')

generator = pipeline(
    'text-generation',
    model = model,
    tokenizer = tokenizer,
)

def _make_joke(start):
    return generator(
            start,
            max_length = 128,
            do_sample = True,
            temperature = 0.4,
            top_p = 0.9,
            repetition_penalty = 1.1,
            eos_token_id = tokenizer.eos_token_id
        )[0]['generated_text']

def make_joke(start):
    text = _make_joke(start)
    tokens = tokenizer(text, return_tensors = 'pt')
    for key in tokens:
        tokens[key] = tokens[key].to('cuda')

    with torch.no_grad():
        logs = model(**tokens).logits[0]
        inp = tokens['input_ids'][0][1:]
        probs = logs.softmax(dim = -1)[torch.arange(logs.shape[0] - 1), inp]
        entropy = -(torch.log(probs) * probs)
        entropy_sum = entropy.sum().cpu().item()
        entropy_mean = entropy.mean().cpu().item()

    return text, (round(entropy_sum, 2), round(entropy_mean, 3))

# %%

with open('dataset.json', 'r', encoding = 'utf-8') as file:
    random_start = json.load(file)

if os.path.exists('dataset.json'):
    with open('dataset.json', 'r', encoding = 'utf-8') as file:
        dataset = json.load(file)
else:
    dataset = []

remember = {}

# %%

bot = telebot.TeleBot('5120352779:AAE6DtD-0tPzle7zTErHDrukf5w7xCLclJ8')

@bot.message_handler(commands = ['start'])
def onstart(message):
    bot.send_message(message.chat.id, text = 'Хайййййййй {0.first_name}. Напиши начало шутки, а я ее продолжу. Если напишешь только "random", то я придумаю щутку сам.'.format(message.from_user))

@bot.message_handler(content_types = ['text'])
def ontext(message : types.Message):
    text = message.text
    user = message.from_user.id
    chat = message.chat.id

    if user in remember:
        print(message.from_user.full_name, 'chose', text)
        if text == '1' or text == '2':
            label = int(text) - 1
            remember[user]['label'] = label
            dataset.append(remember[user])
            with open('dataset.json', 'w', encoding = 'utf-8') as file:
                json.dump(dataset, file, ensure_ascii = False)
            remember.pop(user)
            bot.send_message(chat, text = 'Пасиба, я запомню и учту в следующий раз')
        elif text == '3':
            remember.pop(user)
            bot.send_message(chat, text = 'ладн')
        else:
            bot.send_message(chat, text = 'Оцени шутку выше плиз (напиши 1 или 2) (напиши 3, если нету мнения)')
        return

    if text == 'random':
        text = choice(random_start)

    print('Got:', text)
    if len(text) > 200:
        bot.send_message(chat, text = 'Многа букав. Комп не потянет соре')
        return
    else:
        joke1, ent1 = make_joke(text)
        for _ in range(10):
            joke2, ent2 = make_joke(text)
            if joke1 != joke2:
                break
        if joke1 == joke2:
            bot.send_message(chat, text = 'Я не смог придумать две разные шутки соре')
            return
    joke1 = censor(joke1)
    joke2 = censor(joke2)
    bot.send_message(chat, text = f'Вариант 1:\n{censor(joke1)}\nEntropy (sum, mean): {ent1[0]}, {ent1[1]}\n\nВариант 2:\n{censor(joke2)}\nEntropy (sum, mean): {ent2[0]}, {ent2[1]}\n\nВыбери шутку лучше (напиши 1 или 2) (напиши 3, если нету мнения)')

    print(user, message.from_user.full_name, '|', text, '|', repr(joke1), '|', repr(joke2))

    users = open('users', 'a', encoding = 'utf-8')
    print(str(user) + ' ||||| ' + message.from_user.full_name + ' ||||| ' + text, file = users)
    users.close()

    remember[user] = { 'prompt' : text, 'answer_A' : joke1, 'answer_B' : joke2, 'label' : 0}

bot.infinity_polling(timeout = 10, long_polling_timeout = 5)
