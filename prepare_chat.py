"""Data for the chat model: TinyStories + FineWeb-Edu (one shard) + SmolTalk + everyday-conversations.
Trains an 8192-token BPE with chat special tokens and writes uint16 token files plus a uint8 mask
(1 = assistant token, used for assistant-only loss in the final annealing phase).
python prepare_chat.py   (~2.6 GB download, ~5 min tokenisation, needs ~8 GB RAM)"""
import os, random, numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from common import download, HF
O = 'data/chat/'; R = O + 'raw/'; os.makedirs(R, exist_ok=True); random.seed(0)
V = 8192; SPECIAL = ['<|eot|>', '<|system|>', '<|user|>', '<|assistant|>', '<|end|>']
ts_url = HF + 'roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-'
download(ts_url + 'train.txt', R + 'ts_train.txt', 300_000_000); download(ts_url + 'valid.txt', R + 'ts_valid.txt')
download(HF + 'HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet', R + 'fw.parquet')
st = HF + 'HuggingFaceTB/smol-smoltalk/resolve/main/data/'
for f in ['train-00000-of-00004', 'train-00001-of-00004', 'test-00000-of-00001']: download(st + f + '.parquet', R + f + '.parquet')
download(HF + 'HuggingFaceTB/everyday-conversations-llama3.1-2k/resolve/main/data/train_sft-00000-of-00001.parquet', R + 'everyday.parquet')

split = lambda t: [d.strip() for d in t.split('<|endoftext|>') if d.strip()]
ts = split(open(R + 'ts_train.txt', encoding='utf-8', errors='ignore').read())[:-1]
ts_val = split(open(R + 'ts_valid.txt', encoding='utf-8').read())[:3000]
pf = pq.ParquetFile(R + 'fw.parquet'); fw = []
for i in range(pf.num_row_groups):
    fw += pf.read_row_group(i, columns=['text']).column('text').to_pylist()
    if len(fw) > 90000: break
fw_val, fw = fw[:1500], fw[1500:]
msgs = lambda f: pq.read_table(R + f + '.parquet', columns=['messages']).column('messages').to_pylist()
chat = msgs('train-00000-of-00004') + msgs('train-00001-of-00004'); ev = msgs('everyday')
chat_val = msgs('test-00000-of-00001')[:3000]
print(f'TinyStories {len(ts)}, FineWeb {len(fw)}, SmolTalk {len(chat)}, everyday {len(ev)}', flush=True)

tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
flat = lambda c: '\n'.join(m['content'] for m in c)
sample = random.sample(ts, 60000) + random.sample(fw, 15000) + [flat(c) for c in random.sample(chat, 40000)] + [flat(c) for c in ev]
tok.train_from_iterator(sample, trainers.BpeTrainer(vocab_size=V, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(O + 'tok.json'); S = {s: tok.token_to_id(s) for s in SPECIAL}
ROLE = {'system': S['<|system|>'], 'user': S['<|user|>'], 'assistant': S['<|assistant|>']}

def enc_docs(ds, name):
    with open(O + name + '.bin', 'wb') as f:
        for i in range(0, len(ds), 10000):
            for e in tok.encode_batch(ds[i:i + 10000]): np.array([S['<|eot|>']] + e.ids, dtype=np.uint16).tofile(f)

def enc_chat(cs, name):
    """<|eot|> <|user|> text <|end|> <|assistant|> text <|end|> ...   mask=1 on assistant text + its <|end|>"""
    with open(O + name + '.bin', 'wb') as f, open(O + name + '.mask', 'wb') as g:
        for j in range(0, len(cs), 5000):
            part = cs[j:j + 5000]; encs = iter(e.ids for e in tok.encode_batch([m['content'].strip() for c in part for m in c]))
            ids, mask = [], []
            for c in part:
                ids.append(S['<|eot|>']); mask.append(0)
                for m in c:
                    t = next(encs); ids.append(ROLE.get(m['role'], ROLE['user'])); mask.append(0)
                    ids += t + [S['<|end|>']]; mask += [int(m['role'] == 'assistant')] * (len(t) + 1)
            np.array(ids, dtype=np.uint16).tofile(f); np.array(mask, dtype=np.uint8).tofile(g)

enc_docs(ts, 'ts'); enc_docs(ts_val, 'ts_val'); enc_docs(fw, 'fw'); enc_docs(fw_val, 'fw_val')
enc_chat(chat + ev * 20, 'chat'); enc_chat(chat_val, 'chat_val')   # everyday-conversations upsampled 20x
for k in ['ts', 'fw', 'chat']: print(k, os.path.getsize(O + k + '.bin') // 2 / 1e6, 'M tokens')
