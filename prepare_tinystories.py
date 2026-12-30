"""Download TinyStories (GPT-4 v2), train a 4096-token byte-level BPE and write uint16 token files.
python prepare_tinystories.py   ->  data/ts/{train,valid}.bin, data/ts/tok.json"""
import numpy as np, argparse
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from common import download, HF
p = argparse.ArgumentParser(); p.add_argument('--V', type=int, default=4096); p.add_argument('--mb', type=int, default=300)
a = p.parse_args(); D = 'data/ts/'
base = HF + 'roneneldan/TinyStories/resolve/main/'
download(base + 'TinyStoriesV2-GPT4-train.txt', D + 'train.txt', a.mb * 1_000_000)  # first 300 MB is plenty
download(base + 'TinyStoriesV2-GPT4-valid.txt', D + 'valid.txt')
split = lambda t: [d.strip() for d in t.split('<|endoftext|>') if d.strip()]
docs = split(open(D + 'train.txt', encoding='utf-8', errors='ignore').read())[:-1]
tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(docs[:100000], trainers.BpeTrainer(vocab_size=a.V, special_tokens=['<|eot|>'],
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(D + 'tok.json'); eot = tok.token_to_id('<|eot|>')
def enc(ds, path):
    n = 0
    with open(path, 'wb') as f:
        for i in range(0, len(ds), 10000):
            for e in tok.encode_batch(ds[i:i + 10000]):
                x = np.array([eot] + e.ids, dtype=np.uint16); x.tofile(f); n += len(x)
    return n
nt = enc(docs, D + 'train.bin'); nv = enc(split(open(D + 'valid.txt', encoding='utf-8').read()), D + 'valid.bin')
open(D + 'bytes_per_token.txt', 'w').write(str(sum(len(d.encode()) for d in docs) / nt))
print(f'{len(docs)} stories, {nt/1e6:.1f}M train tokens, {nv/1e6:.1f}M val tokens')
