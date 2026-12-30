"""python sample.py checkpoints/tinystories_5min.pt "Once upon a time" "Lily wanted to"
(tokenizer: data/ts/tok.json, or set TOK=path/to/tok.json)"""
import os, sys, torch
from tokenizers import Tokenizer
from model import load
model, cfg = load(sys.argv[1])
tok = Tokenizer.from_file(os.environ.get('TOK', 'data/ts/tok.json' if os.path.exists('data/ts/tok.json') else 'checkpoints/tinystories_tok.json'))
eot = tok.token_to_id('<|eot|>'); torch.manual_seed(1)
for pr in sys.argv[2:] or ['Once upon a time']:
    x = torch.tensor([[eot] + tok.encode(pr).ids])
    with torch.no_grad():
        for _ in range(200):
            lg = model(x[:, -cfg.T:])[0, -1].float() / 0.8
            v, i = lg.topk(40); nxt = i[torch.multinomial(v.softmax(-1), 1)]
            if nxt.item() == eot: break
            x = torch.cat([x, nxt[None]], 1)
    print(tok.decode(x[0, 1:].tolist()), '\n')
