"""Talk to the chat model.
python chat.py                                   # interactive, uses checkpoints/chat17m.pt
python chat.py checkpoints/chat17m.pt "Hi! What is your favorite color?"   # one-shot"""
import os, sys, torch
from tokenizers import Tokenizer
from model import load
path = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/chat17m.pt'
model, cfg = load(path); model.float()
tok = Tokenizer.from_file(os.environ.get('TOK', 'checkpoints/chat_tok.json'))
S = {t: tok.token_to_id(t) for t in ['<|eot|>', '<|user|>', '<|assistant|>', '<|end|>']}

@torch.no_grad()
def generate(ids, temp=0.5, top_k=40, max_new=200, rep_pen=1.15):
    x = torch.tensor([ids]); out = []
    for _ in range(max_new):
        lg = model(x[:, -cfg.T:])[0, -1].float()
        for t in set(out[-64:]): lg[t] = lg[t] / rep_pen if lg[t] > 0 else lg[t] * rep_pen
        v, i = (lg / temp).topk(top_k); nxt = i[torch.multinomial(v.softmax(-1), 1)].item()
        if nxt in (S['<|end|>'], S['<|eot|>']): break
        out.append(nxt); x = torch.cat([x, torch.tensor([[nxt]])], 1)
    return out

hist = [S['<|eot|>']]
def turn(msg):
    global hist
    hist += [S['<|user|>']] + tok.encode(msg).ids + [S['<|end|>'], S['<|assistant|>']]
    out = generate(hist); hist += out + [S['<|end|>']]
    return tok.decode(out).strip()

torch.manual_seed(0)
if len(sys.argv) > 2:
    for m in sys.argv[2:]: print('you>', m); print('bot>', turn(m), '\n')
else:
    print('mini LLM chat | empty line = new conversation | Ctrl+C = quit')
    while True:
        m = input('you> ').strip()
        if not m: hist = [S['<|eot|>']]; print('(new conversation)'); continue
        print('bot>', turn(m))
