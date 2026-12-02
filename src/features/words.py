"""Word features: does the name read as English words? (for dictionary DGAs)

Dictionary DGAs (matsnu, nymaim2, suppobox, ...) glue real words together
('kneemanualgirl'), so the 74 features, which measure how random a name looks,
see them as legitimate. These 4 features measure the words instead:

    n_words             number of dictionary words in the name
    word_coverage       share of the name's characters that are inside those words
    longest_word        length of the longest dictionary word
    longest_word_ratio  longest_word / length of the name

The name is split into its most likely words with wordninja (a word list of
~126k English words and common web names, ranked by frequency). Only words of at
least MIN_LEN letters count: with 3, random strings pick up accidental words
('gqspwpsurdun' -> 'sur', 'dun').

    'kneemanualgirl'  -> knee manual girl  -> 3 words, coverage 1.00, longest 6
    'gqspwpsurdun'    -> gq sp wp sur dun  -> 0 words, coverage 0.00
    'google'          -> google            -> 1 word,  coverage 1.00, longest 6

No leakage: the word list comes from outside the dataset and is not learned from
our labels, so (unlike the n-gram and Markov counts) no out-of-fold step is needed.
Computed on the same text as the other name features: subdomain + name, no dots.

    from src.features.words import build_word_features
    words = build_word_features(train, val, test)    # {"train": ..., "val": ..., "test": ...}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import wordninja
from joblib import Parallel, delayed

from src.features.split import add_split_columns

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/features"
MIN_LEN = 4
COLUMNS = ["n_words", "word_coverage", "longest_word", "longest_word_ratio"]

_MODEL = wordninja.DEFAULT_LANGUAGE_MODEL
WORDS = frozenset(_MODEL._wordcost)   # the word list wordninja splits with


def word_stats(text):
    """The 4 word features of one text (subdomain + name, no dots)."""
    text = text.lower()
    if not text:
        return 0, 0.0, 0, 0.0
    words = [t for t in _MODEL.split(text) if len(t) >= MIN_LEN and t in WORDS]
    longest = max(map(len, words), default=0)
    return len(words), sum(map(len, words)) / len(text), longest, longest / len(text)


def word_features(texts):
    """The 4 word features of every text, as a table with the same index."""
    rows = [word_stats(t) for t in texts]
    return pd.DataFrame(rows, index=texts.index, columns=COLUMNS).astype(
        {"n_words": "int16", "longest_word": "int16",
         "word_coverage": "float32", "longest_word_ratio": "float32"})


def _parallel(texts, n_jobs, chunk=50_000):
    parts = Parallel(n_jobs=n_jobs)(
        delayed(word_features)(texts.iloc[i:i + chunk]) for i in range(0, len(texts), chunk))
    return pd.concat(parts)


def build_word_features(train, val, test, n_jobs=-1, use_cache=True, cache_dir=CACHE):
    """Word features of train, val and test (same rows as the inputs), cached on disk."""
    files = {name: Path(cache_dir) / f"words_{name}.pkl" for name in ("train", "val", "test")}
    parts = {"train": train, "val": val, "test": test}
    if use_cache and all(f.exists() for f in files.values()):
        out = {name: pd.read_pickle(f) for name, f in files.items()}
        for name, d in parts.items():
            if not out[name].index.equals(d.index):
                raise ValueError("cached word features do not match the split; "
                                 "delete data/processed/features/words_*.pkl and rerun")
        return out
    out = {name: _parallel(add_split_columns(d)["text"], n_jobs) for name, d in parts.items()}
    if use_cache:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        for name, t in out.items():
            t.to_pickle(files[name])
    return out
