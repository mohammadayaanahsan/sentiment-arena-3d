import re, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ZeroGPU par chhoti booking, CPU Space par bina decorator ke chalega
try:
    import spaces
    gpu = spaces.GPU(duration=3)
except ImportError:
    gpu = lambda f: f

USERNAME = "muhammadayaan"
BERT_REPO = f"{USERNAME}/bert-base-imdb-sentiment"
CNN_REPO = f"{USERNAME}/kim-cnn-imdb-sentiment"
LABELS = ["negative", "positive"]

# ---------- Kim (2014) CNN ----------
class KimCNN(nn.Module):
    def __init__(self, vocab_size, n_filters=100, sizes=(3, 4, 5), dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 300, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(300, n_filters, k) for k in sizes])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(sizes), 2)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        feats = [F.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, 1)))

vocab = json.load(open(hf_hub_download(CNN_REPO, "cnn_vocab.json")))
itos, MAX_LEN = vocab["itos"], vocab["max_len"]
stoi = {w: i for i, w in enumerate(itos)}

cnn = KimCNN(len(itos))
cnn.load_state_dict(torch.load(hf_hub_download(CNN_REPO, "cnn_non-static.pt"), map_location="cpu"))
cnn.eval()

def tokenize(t):
    t = re.sub(r"<br\s*/?>", " ", t.lower())
    return re.findall(r"[a-z0-9']+|[!?.,]", t)

def encode_cnn(text):
    ids = [stoi.get(w, 1) for w in tokenize(text)][:MAX_LEN]
    ids = ids + [0] * (MAX_LEN - len(ids))
    return torch.tensor([ids])

# ---------- BERT ----------
tok = AutoTokenizer.from_pretrained(BERT_REPO)
bert = AutoModelForSequenceClassification.from_pretrained(BERT_REPO).eval()

def result(logits, ms):
    p = torch.softmax(logits, dim=-1)[0]
    idx = int(p.argmax())
    return {
        "label": LABELS[idx],
        "confidence": round(float(p[idx]), 4),
        "positive_prob": round(float(p[1]), 4),
        "negative_prob": round(float(p[0]), 4),
        "latency_ms": round(ms, 1),
    }

@gpu
def _infer(text):
    with torch.no_grad():
        t0 = time.perf_counter()
        cnn_logits = cnn(encode_cnn(text))
        cnn_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        enc = tok(re.sub(r"<br\s*/?>", " ", text), truncation=True,
                  max_length=256, return_tensors="pt")
        bert_logits = bert(**enc).logits
        bert_ms = (time.perf_counter() - t0) * 1000
    return {"cnn": result(cnn_logits, cnn_ms), "bert": result(bert_logits, bert_ms)}

_cache = {}

def predict(text):
    if not text or not text.strip():
        raise gr.Error("Please enter some text.")
    key = text.strip()
    if key in _cache:
        return _cache[key]          # GPU use nahi hua, quota bacha
    out = _infer(key)
    if len(_cache) > 500:
        _cache.pop(next(iter(_cache)))
    _cache[key] = out
    return out

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=5, label="Movie review"),
    outputs=gr.JSON(label="Results"),
    api_name="predict",
    title="Sentiment: Kim CNN (2014) vs BERT (2018)",
    description="Both models trained on IMDB 50K. Returns label, confidence and latency for each.",
    examples=[["This movie was absolutely wonderful, I loved every minute."],
              ["A boring, predictable mess. I wanted my money back."]],
)

if __name__ == "__main__":
    demo.launch()