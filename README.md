# Sentiment Arena: Kim CNN vs BERT

An interactive 3D web app that compares two research papers on the **same task**: sentiment classification of IMDB movie reviews. Type a review, and both models (Kim CNN 2014 and BERT-base 2018) predict its sentiment live. The results appear in a Three.js 3D scene.

<img width="934" height="432" alt="screenshot-4-live" src="https://github.com/user-attachments/assets/b5fa98a5-def0-4f08-947b-d00076f04851" />
<img width="932" height="437" alt="screenshot-3-architecture" src="https://github.com/user-attachments/assets/d885c8aa-d50e-4fd4-ad46-44e4da273009" />
<img width="922" height="424" alt="screenshot-2-benchmarks" src="https://github.com/user-attachments/assets/88226615-cd5c-43eb-af42-cf697d82bf70" />
<img width="936" height="433" alt="screenshot-1-dataset" src="https://github.com/user-attachments/assets/7bc3f50c-bd6c-4b5b-afd3-16a1705014b0" />





## Quick links

| What | Link |
|---|---|
| Live demo (3D frontend) | https://mohammadayaanahsan.github.io/sentiment-arena-3d/ |
| Hugging Face Space (API) | https://huggingface.co/spaces/muhammadayaan/sentiment-bert-vs-cnn |
| Model: Kim CNN | https://huggingface.co/muhammadayaan/kim-cnn-imdb-sentiment |
| Model: BERT-base | https://huggingface.co/muhammadayaan/bert-base-imdb-sentiment |
| Training / evaluation notebook | [Sentiment_Arena.ipynb](Sentiment_Arena.ipynb) (also on [Google Colab](https://colab.research.google.com/drive/12rDL_MpizTbrDiQmpVmuM-UdwrA_9xIP?usp=sharing)) |
| Demo video | [ADD VIDEO LINK HERE] |

## Papers compared

1. Y. Kim. *Convolutional Neural Networks for Sentence Classification.* EMNLP 2014. [arXiv:1408.5882](https://arxiv.org/abs/1408.5882)
2. J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* 2018. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)

Both papers address text classification (including sentiment analysis) with very different ideas: a small CNN over word vectors vs a large pre-trained Transformer.

## Experimental setup

- **Dataset:** IMDB 50K movie reviews (50,000 reviews, balanced positive and negative).
- **Split (fixed seed 42, stratified):** 40,000 train / 5,000 validation / 5,000 test. Both models use the **same** test set.
- **Preprocessing:** HTML tags (`<br />`) removed. The CNN uses lowercase word tokens (max 400 tokens). BERT uses its own WordPiece tokenizer (max 256 tokens).
- **Kim CNN (non-static):** word2vec (GoogleNews, 300-d) embeddings fine-tuned during training; filter windows 3, 4, 5 with 100 filters each; dropout 0.5; Adadelta; early stopping on validation accuracy.
- **BERT-base:** `bert-base-uncased` fine-tuned for 2 epochs (batch size 32, learning rate 2e-5, AdamW, mixed precision).
- **Metrics:** accuracy and F1 on the test set, inference speed on GPU and on CPU, model size.

## Results (IMDB test set, 5,000 reviews)

| Metric | Kim CNN | BERT-base |
|---|---|---|
| Accuracy | 90.34% | 93.08% |
| F1 | 90.15% | 93.06% |
| Parameters | 19.8M | 109.5M |
| File size | 79 MB | 439 MB |
| CPU time per review | about 5.6 ms | about 514 ms |
| GPU throughput (reviews/s) | about 5,040 | about 352 |

CPU and GPU speeds are averages over repeated runs in Google Colab.

**Key takeaway:** BERT is about 2.7 percentage points more accurate, while the CNN is about 90x faster on CPU and about 5.5x smaller. Neither is "better" in every situation. It is a trade-off between accuracy and cost.

**Note on the papers' reported numbers:** the original papers report results on other benchmarks (for example SST-2 and other datasets), not on IMDB 50K, so the numbers are not directly comparable. See the report for the discussion.

## How it works

```
Browser (Three.js frontend on GitHub Pages)
        |
        v
Cloudflare Worker (proxy, holds the Hugging Face token as a secret)
        |
        v
Hugging Face Space (Gradio API) -> Kim CNN + BERT-base
```

- The frontend sends the review text to the API and draws the **live** results. Nothing is hard-coded.
- **No tokens or secrets are stored in this repository.** The Hugging Face token lives only in the Cloudflare Worker's secret storage.
- Repeated reviews are cached to save free GPU quota.

## 3D scene guide

- **Pillar height** = model confidence
- **Colour** = predicted sentiment (green = positive, red = negative)
- **Orbiting dot speed** = inference speed
- **Rings:** the CNN has 3 rings (its 3 filter sizes) and BERT has 12 rings (its 12 Transformer layers)
- An arc shows whether the two models **agree or disagree**
- Rotate by dragging, zoom with the scroll wheel, hover for details. There is also a guided tour, plus extra views (Architecture, Pipeline, Race, Confidence, Benchmarks, Dataset).

## Repository contents

| File | Purpose |
|---|---|
| `index.html` | The Three.js frontend |
| `app.py` | The Gradio app running on the Hugging Face Space (loads both models) |
| `Sentiment_Arena.ipynb` | Training and evaluation notebook (Google Colab) |

## Run locally

**Frontend only**

1. Download or clone this repository.
2. Open the folder in VS Code and start `index.html` with the Live Server extension (or any static file server).
3. Pick an example or type a review, then press **Compare models**.

**Whole project locally (optional)**

```
pip install torch transformers gradio huggingface_hub "numpy<2"
python app.py
```

Then set `SPACE_URL` in `index.html` to `http://127.0.0.1:7860`.

## Notes

- The live demo uses a free ZeroGPU Space. If its daily quota is used up, please try again later or watch the demo video.
- The first request may take a while if the Space is waking up.

## Credits and references

- Kim (2014) and Devlin et al. (2018), papers listed above
- IMDB Large Movie Review Dataset: Maas et al. (2011)
- Word vectors: word2vec GoogleNews (Mikolov et al., 2013), loaded through gensim
- Libraries: PyTorch, Hugging Face Transformers, Gradio, scikit-learn, Three.js
- Hosting: Hugging Face Hub and Spaces, Cloudflare Workers, GitHub Pages
