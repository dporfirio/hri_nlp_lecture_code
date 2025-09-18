"""
sentiment_triple.py

Sentiment via:
  1) Bag-of-Words + WordNet similarity
  2) Word2Vec centroid similarity (Gensim)
  3) Llama 2 7B via Ollama

Usage:
  python sentiment_triple.py "I absolutely adore how intuitive this robot is!" \
      --w2v_model glove-wiki-gigaword-100 --sim_threshold 0.8

Other model choices: word2vec-google-news-300 (large, better coverage)
"""

import argparse
import json
import math
import re
from functools import lru_cache
from typing import Dict, Iterable, List, Tuple

# ------------------------- Tokenizer -------------------------
_tokenizer = re.compile(r"[A-Za-z']+")

def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _tokenizer.findall(text)]

# ------------------------- WordNet BoW -------------------------
import nltk
from nltk.corpus import wordnet as wn

def _ensure_nltk_data():
    try:
        wn.synsets("test")
    except LookupError:
        nltk.download("wordnet")
        nltk.download("omw-1.4")

_ensure_nltk_data()

POSITIVE_WORDS = {
    "good","great","excellent","amazing","awesome","love","like","enjoy","fantastic","happy",
    "pleasant","wonderful","positive","superb","cool","best","delight","satisfying","easy",
    "helpful","impressive","nice","success","wins","win","better","intuitive","smooth"
}
NEGATIVE_WORDS = {
    "bad","terrible","awful","hate","dislike","annoying","horrible","worst","sad",
    "unpleasant","disappointed","disappointing","difficult","hard","buggy","broken",
    "slow","confusing","problem","issues","worse","failure","fails","fail","clunky"
}

@lru_cache(maxsize=1024)
def _synsets(word: str):
    return wn.synsets(word)

@lru_cache(maxsize=8192)
def _max_wup_similarity(word: str, seeds_tuple: Tuple[str, ...]) -> float:
    w_syns = _synsets(word)
    if not w_syns:
        return 0.0
    max_sim = 0.0
    for seed in seeds_tuple:
        for s_syn in _synsets(seed):
            for w_syn in w_syns:
                try:
                    sim = w_syn.wup_similarity(s_syn)
                except Exception:
                    sim = None
                if sim is not None and sim > max_sim:
                    max_sim = sim
    return max_sim or 0.0

def bow_wordnet_sentiment(text: str, sim_threshold: float = 0.8) -> Dict[str, object]:
    tokens = tokenize(text)
    pos_hits = 0
    neg_hits = 0
    pos_sim_sum = 0.0
    neg_sim_sum = 0.0
    details = []

    pos_tuple = tuple(POSITIVE_WORDS)
    neg_tuple = tuple(NEGATIVE_WORDS)

    for tok in tokens:
        contrib = 0.0
        why = None
        if tok in POSITIVE_WORDS:
            pos_hits += 1
            contrib = 1.0
            why = f"exact_pos({tok})"
        elif tok in NEGATIVE_WORDS:
            neg_hits += 1
            contrib = -1.0
            why = f"exact_neg({tok})"
        else:
            pos_sim = _max_wup_similarity(tok, pos_tuple)
            neg_sim = _max_wup_similarity(tok, neg_tuple)
            if pos_sim >= sim_threshold or neg_sim >= sim_threshold:
                if pos_sim > neg_sim:
                    pos_sim_sum += pos_sim
                    contrib = pos_sim
                    why = f"sim_pos({tok}:{pos_sim:.2f})"
                elif neg_sim > pos_sim:
                    neg_sim_sum += neg_sim
                    contrib = -neg_sim
                    why = f"sim_neg({tok}:{neg_sim:.2f})"
                else:
                    why = f"sim_tie({tok}:{pos_sim:.2f})"
        if why:
            details.append({"token": tok, "contribution": round(contrib, 4), "why": why})

    score = (pos_hits - neg_hits) + (pos_sim_sum - neg_sim_sum)
    label = "positive" if score > 1e-9 else "negative" if score < -1e-9 else "neutral"
    return {
        "approach": "bag_of_words+wordnet",
        "label": label,
        "score": round(score, 4),
        "pos_hits": pos_hits,
        "neg_hits": neg_hits,
        "pos_sim_total": round(pos_sim_sum, 4),
        "neg_sim_total": round(neg_sim_sum, 4),
        "sim_threshold": sim_threshold,
        "token_details": details,
    }

# ------------------------- Word2Vec Sentiment -------------------------
# Centroid approach: average vectors for POS seeds and NEG seeds.
# Sentence vector = average of token vectors (OOV ignored).
# Score = cos(sim(sentence, POS_centroid)) - cos(sim(sentence, NEG_centroid)).
from gensim import downloader as api

_w2v_cache = {}

def _load_w2v(model_name: str):
    if model_name not in _w2v_cache:
        _w2v_cache[model_name] = api.load(model_name)  # downloads on first use
    return _w2v_cache[model_name]

def _avg_vec(words: List[str], kv):
    vecs = []
    for w in words:
        if w in kv:
            vecs.append(kv[w])
    if not vecs:
        return None
    return sum(vecs) / len(vecs)

def _cos(a, b) -> float:
    if a is None or b is None:
        return 0.0
    na = float((a**2).sum()) ** 0.5
    nb = float((b**2).sum()) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float((a @ b) / (na * nb))

def w2v_sentiment(
    text: str,
    model_name: str = "glove-wiki-gigaword-100",
    min_tokens: int = 1,
) -> Dict[str, object]:
    kv = _load_w2v(model_name)
    tokens = [t for t in tokenize(text) if t in kv]
    if len(tokens) < min_tokens:
        return {
            "approach": f"word2vec:{model_name}",
            "label": "neutral",
            "score": 0.0,
            "warning": "Not enough in-vocabulary tokens for this model.",
            "num_iv_tokens": len(tokens),
        }

    pos_centroid = _avg_vec(list(POSITIVE_WORDS & set(kv.key_to_index.keys())), kv)
    neg_centroid = _avg_vec(list(NEGATIVE_WORDS & set(kv.key_to_index.keys())), kv)
    sent_vec = _avg_vec(tokens, kv)

    pos_sim = _cos(sent_vec, pos_centroid)
    neg_sim = _cos(sent_vec, neg_centroid)
    score = pos_sim - neg_sim

    # Soft margin around 0 for neutrality
    eps = 1e-4
    label = "positive" if score > eps else "negative" if score < -eps else "neutral"

    return {
        "approach": f"word2vec:{model_name}",
        "label": label,
        "score": round(float(score), 4),
        "pos_sim": round(float(pos_sim), 4),
        "neg_sim": round(float(neg_sim), 4),
        "num_iv_tokens": len(tokens),
        "iv_tokens": tokens[:50],  # debug cap
    }

# ------------------------- Ollama (Llama 2 7B) -------------------------
def ollama_sentiment(text: str, model: str = "llama2:7b") -> Dict[str, object]:
    try:
        import ollama
    except ImportError:
        return {
            "approach": "ollama_llama2_7b",
            "error": "Python package 'ollama' not installed. Try: pip install ollama",
        }

    system_msg = (
        "You are a precise sentiment classifier. "
        "Classify user text as 'positive', 'negative', or 'neutral' only. "
        "Return strict JSON: {\"label\": ..., \"explanation\": ...}."
    )
    user_msg = (
        "Classify the sentiment of the following sentence.\n\n"
        f"Sentence: {text}\n\n"
        'Return JSON with keys "label" (one of: positive, negative, neutral) and "explanation".'
    )
    try:
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            options={"temperature": 0},
        )
        content = resp["message"]["content"].strip()
        parsed = None
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                parsed = json.loads(content[start : end + 1])

        if not parsed or "label" not in parsed:
            return {
                "approach": "ollama_llama2_7b",
                "error": "Could not parse JSON from model.",
                "raw": content,
            }

        label = str(parsed.get("label", "")).strip().lower()
        if label not in {"positive", "negative", "neutral"}:
            label = "neutral"

        return {
            "approach": "ollama_llama2_7b",
            "label": label,
            "explanation": str(parsed.get("explanation", "")).strip(),
            "raw_model_output": content,
        }

    except Exception as e:
        return {
            "approach": "ollama_llama2_7b",
            "error": f"Ollama call failed: {e}",
        }

# ------------------------- Orchestrator / CLI -------------------------
def analyze(
    text: str,
    sim_threshold: float = 0.8,
    w2v_model: str = "glove-wiki-gigaword-100",
    ollama_model: str = "llama2:7b",
) -> Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]:
    bow_res = bow_wordnet_sentiment(text, sim_threshold=sim_threshold)
    w2v_res = w2v_sentiment(text, model_name=w2v_model)
    ollama_res = ollama_sentiment(text, model=ollama_model)
    return bow_res, w2v_res, ollama_res

def main():
    parser = argparse.ArgumentParser(description="Triple sentiment analysis: WordNet, Word2Vec, Ollama.")
    parser.add_argument("sentence", type=str, help="Sentence to analyze (wrap in quotes).")
    parser.add_argument("--sim_threshold", type=float, default=0.8, help="WordNet similarity threshold.")
    parser.add_argument("--w2v_model", type=str, default="glove-wiki-gigaword-100",
                        help="Gensim model name (e.g., glove-wiki-gigaword-100 or word2vec-google-news-300).")
    parser.add_argument("--ollama_model", type=str, default="llama2:7b", help="Ollama model tag.")
    args = parser.parse_args()

    bow_res, w2v_res, ollama_res = analyze(
        args.sentence,
        sim_threshold=args.sim_threshold,
        w2v_model=args.w2v_model,
        ollama_model=args.ollama_model,
    )
    print("\n=== Bag-of-Words + WordNet ===")
    print(json.dumps(bow_res, indent=2))
    print("\n=== Word2Vec ===")
    print(json.dumps(w2v_res, indent=2))
    print("\n=== Ollama (Llama 2 7B) ===")
    print(json.dumps(ollama_res, indent=2))

if __name__ == "__main__":
    main()
