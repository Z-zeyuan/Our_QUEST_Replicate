import os
import random
from collections import Counter, defaultdict
from typing import List, Dict

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm
import openai

# ---------------------------
# NLTK setup
# ---------------------------
nltk_packages = ["punkt", "stopwords"]
for pkg in nltk_packages:
    try:
        nltk.data.find(pkg)
    except:
        nltk.download(pkg)

stop_words = set(stopwords.words("english"))

# ---------------------------
# LLM function
# ---------------------------
def init_chatgpt(api_key: str):
    openai.api_key = api_key

def ask_sample_file(sql_query: str, sql_query_description: str, text: str, model: str = "gpt-4o") -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content":
         f"""I have a text, SQL and SQL descriptions. Please determine whether the attributes provided by the SQL and the text belong to the same category, such as sports, finance, etc.
Below is the query and query description: {sql_query!s}, {sql_query_description!s}
Here is the text: {text!s}
### Only output True/False
"""
         }
    ]
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        max_tokens=32,
        n=1,
        temperature=0.0
    )
    return response.choices[0].message["content"].strip()

# ---------------------------
# Text utilities
# ---------------------------
def summarize_text(text: str, top_sentences: int = 3) -> str:
    """Extract top sentences based on word frequency."""
    sentences = nltk.sent_tokenize(text)
    if len(sentences) <= top_sentences:
        return " ".join(sentences)

    word_freq = Counter(
        w.lower() for sent in sentences for w in word_tokenize(sent)
        if w.isalpha() and w.lower() not in stop_words
    )

    sent_scores = {sent: sum(word_freq.get(w.lower(), 0) for w in word_tokenize(sent)) for sent in sentences}
    top_sents = sorted(sent_scores, key=sent_scores.get, reverse=True)[:top_sentences]
    ordered = [s for s in sentences if s in set(top_sents)]
    return " ".join(ordered)

# ---------------------------
# YAKE-like keyword extraction
# ---------------------------
def yake_like_keywords(text: str, top_k: int = 20, max_words: int = 3) -> List[str]:
    sents = sent_tokenize(text)
    cand = []
    for s in sents:
        toks = [t.lower() for t in word_tokenize(s) if t.isalpha()]
        cur = []
        for t in toks:
            if t in stop_words:
                if cur:
                    cand.append(" ".join(cur))
                    cur = []
            else:
                cur.append(t)
                if len(cur) > max_words:
                    cur.pop(0)
                cand.append(" ".join(cur))
        if cur:
            cand.append(" ".join(cur))
    # Score by frequency and simple word rarity
    freq = Counter(cand)
    token_counts = Counter([w for s in sents for w in word_tokenize(s.lower()) if w.isalpha()])
    scores = {}
    for phrase, f in freq.items():
        words = phrase.split()
        rar = sum((1.0 / (1 + token_counts[w])) for w in words)
        scores[phrase] = f * rar
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [p for p, _ in top]

# ---------------------------
# TF-IDF utilities
# ---------------------------
def build_tfidf(corpus_texts: List[str], max_features: int = 3000, ngram_range: tuple = (1, 2)):
    vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words='english')
    X = vec.fit_transform(corpus_texts)
    return vec, X

def get_cluster_tfidf_keywords(vec, X, pos_indices, top_k=30):
    scores = X[pos_indices].sum(axis=0)
    scores = scores.A1 if hasattr(scores, 'A1') else scores  # handle sparse
    top_ids = scores.argsort()[-top_k:][::-1]
    terms = [vec.get_feature_names_out()[i] for i in top_ids]
    return terms

# ---------------------------
# Candidate filtering
# ---------------------------
def filter_by_keywords_and_tfidf(origin_files: List[str], file_lake_dir: str, merged_keywords: Dict[str, int],
                                 min_matches: int = 1) -> List[str]:
    candidates = []
    kw_set = set(merged_keywords.keys())
    for fname in tqdm(origin_files, desc="Keyword/TF-IDF filtering"):
        path = os.path.join(file_lake_dir, fname, "no_title.txt")
        try:
            text = open(path, encoding='utf-8', errors='ignore').read()
        except FileNotFoundError:
            continue
        text_lower = text.lower()
        matches = sum(1 for kw in kw_set if kw in text_lower)
        if matches >= min_matches:
            candidates.append(fname)
    return candidates

# ---------------------------
# Main hybrid function
# ---------------------------
def get_document_index(OPENAI_KEY: str, sql_query: str, sql_query_description: str,
                              all_file_list: List[str], file_lake_dir: str,
                              sample_n: int = 15, top_keywords: int = 20, min_matches: int = 18,
                              trim_chars: int = 5000) -> List[str]:
    """
    Hybrid TF-IDF + YAKE candidate selection:
        1. Sample docs and use LLM to find positive samples.
        2. Extract YAKE phrases from positive samples.
        3. Compute global TF-IDF and select top keywords from positive samples.
        4. Merge YAKE + TF-IDF keywords.
        5. Filter remaining docs by presence of merged keywords.
    """
    init_chatgpt(OPENAI_KEY)
    random.seed(42)
    sample_list = random.sample(all_file_list, min(sample_n, len(all_file_list)))
    origin_list = [f for f in all_file_list if f not in sample_list]

    # Step 1: LLM labeling
    positive_samples = []
    for fname in tqdm(sample_list, desc="LLM labeling samples"):
        path = os.path.join(file_lake_dir, fname, "no_title.txt")
        try:
            text = open(path, encoding='utf-8', errors='ignore').read()[:trim_chars]
        except FileNotFoundError:
            continue
        ans = ask_sample_file(sql_query, sql_query_description, text)
        if ans.lower() in {"true", "yes", "y"}:
            positive_samples.append(fname)

    if not positive_samples:
        positive_samples = sample_list.copy()

    # Step 2: YAKE phrases
    merged_yake = Counter()
    for fname in positive_samples:
        path = os.path.join(file_lake_dir, fname, "no_title.txt")
        text = open(path, encoding='utf-8', errors='ignore').read()[:trim_chars]
        summary = summarize_text(text)
        phrases = yake_like_keywords(summary, top_k=top_keywords)
        for p in phrases:
            merged_yake[p] += 1

    # Step 3: TF-IDF
    # build corpus texts
    corpus_texts = []
    fname_to_idx = {}
    for idx, fname in enumerate(all_file_list):
        path = os.path.join(file_lake_dir, fname, "no_title.txt")
        try:
            text = open(path, encoding='utf-8', errors='ignore').read()[:trim_chars]
        except FileNotFoundError:
            text = ""
        corpus_texts.append(text)
        fname_to_idx[fname] = idx

    vec, X = build_tfidf(corpus_texts, max_features=3000, ngram_range=(1, 2))
    pos_indices = [fname_to_idx[fname] for fname in positive_samples]
    tfidf_keywords = get_cluster_tfidf_keywords(vec, X, pos_indices, top_k=top_keywords)

    # Step 4: merge YAKE + TF-IDF
    for kw in tfidf_keywords:
        merged_yake[kw] += 1  # simple count merge

    # Step 5: filter origin documents
    candidates = filter_by_keywords_and_tfidf(origin_list, file_lake_dir, merged_yake, min_matches=min_matches)

    # Include positive samples
    final_list = positive_samples + candidates
    return final_list
