"""
workload.py: deterministic request traces.

    python workload.py --fetch    # download the prompt text once (on the server), print its SHA-256
    python workload.py            # print a small sample trace

Prompts are windows of real English text (a public-domain novel from Project
Gutenberg), tokenized with the GPT-2 tokenizer. The text file lives in data/,
which is kept out of git; its source and hash are recorded in TEXT_URL and by
text_sha256().
"""

import argparse
import hashlib
import os
import urllib.request

import numpy as np

from engine import Request

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"   # Pride and Prejudice, Jane Austen
TEXT_PATH = os.path.join(HERE, "data", "pg1342.txt")


def fetch_text(url=TEXT_URL, path=TEXT_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp, open(path, "wb") as fh:
        fh.write(resp.read())
    return text_sha256(path)


def text_sha256(path=TEXT_PATH):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_corpus(path=TEXT_PATH):
    """The book as one list of GPT-2 token ids, without the Project Gutenberg
    header and licence."""
    from transformers import GPT2TokenizerFast
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1 and end != -1:
        text = text[text.index("\n", start) + 1:end]
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.model_max_length = 10 ** 9          # we only cut windows from it; silence the length warning
    return tok.encode(text)


def lognormal_lengths(rng, n, median, sigma, lo, hi):
    x = np.exp(rng.normal(np.log(median), sigma, n))
    return np.clip(np.round(x), lo, hi).astype(int)


def make_trace(n, rate, seed, corpus,
               prompt_median=96, prompt_sigma=0.6, prompt_clip=(16, 384),
               out_median=96, out_sigma=0.8, out_clip=(8, 512)):
    """n requests with Poisson arrivals at `rate` requests/s (rate=None: all at
    time 0). Everything comes from one integer seed. Lengths and prompt windows
    are drawn before the arrival gaps, and the gaps are unit exponentials divided
    by the rate, so one seed gives the same requests at every rate, only spaced
    differently in time."""
    rng = np.random.default_rng(seed)
    P = lognormal_lengths(rng, n, prompt_median, prompt_sigma, *prompt_clip)
    N = lognormal_lengths(rng, n, out_median, out_sigma, *out_clip)
    starts = rng.integers(0, len(corpus) - P + 1)
    unit_gaps = rng.exponential(1.0, n)
    arrivals = np.zeros(n) if rate is None else np.cumsum(unit_gaps) / rate
    return [Request(rid=i, arrival=float(arrivals[i]),
                    prompt=corpus[starts[i]:starts[i] + P[i]], max_new_tokens=int(N[i]))
            for i in range(n)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        print("downloaded", TEXT_URL, "sha256", fetch_text())
    corpus = load_corpus()
    print(f"corpus: {len(corpus)} tokens, sha256 {text_sha256()}")
    trace = make_trace(1000, rate=10.0, seed=0, corpus=corpus)
    P = np.array([len(r.prompt) for r in trace])
    N = np.array([r.max_new_tokens for r in trace])
    print(f"1000 requests @ 10 req/s: prompt median {np.median(P):.0f} (min {P.min()}, max {P.max()}), "
          f"output median {np.median(N):.0f} (min {N.min()}, max {N.max()}), "
          f"last arrival {trace[-1].arrival:.1f} s")
    for r in trace[:3]:
        print(r.rid, f"{r.arrival:.3f}s", len(r.prompt), r.max_new_tokens)
