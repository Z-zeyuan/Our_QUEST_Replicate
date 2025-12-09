"""
Chunk-first BM25 + Query Expansion pipeline with optional cheap local dense re-rank.

- Respects base chunks (split by '#' * 50 + '\n'), then semantically segments each chunk.
- Builds BM25 index over chunk-constrained segments.
- Query expansion: YAKE-like phrases + WordNet synonyms.
- Retrieval: BM25 -> substring fallback -> token-overlap fallback -> longest fallback.
- Optional: cheap dense re-rank that embeds only the top-N candidate segments per file/attribute.
- Writes strict-format candi/<file>.txt as:
    <attribute>
    Candidate Sentence: <text or empty>
    Candidate Sentence: ...
    (blank line)
"""

from collections import Counter, defaultdict
from typing import List, Tuple, Dict
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords, wordnet
from tqdm.auto import tqdm
from rank_bm25 import BM25Okapi
import openai

# Optional dense re-ranker (cheapest good model)
try:
    from sentence_transformers import SentenceTransformer, util
    EMBEDDER_AVAILABLE = True
except Exception:
    EMBEDDER_AVAILABLE = False

# Ensure required NLTK resources
for _pkg in ("punkt", "stopwords", "wordnet"):
    try:
        nltk.data.find(_pkg)
    except Exception:
        nltk.download(_pkg)

STOP = set(stopwords.words("english"))
CHUNK_DELIM = '#' * 50 + '\n'

import os
import random
from tqdm import tqdm
import pandas as pd

def get_result(sql_query, sql_query_description, sample_flist, data, file_candidate_dir, model="gpt-4o"):
    """
    For each file id in sample_flist:
      - read data + <file>/no_title.txt
      - call ask_sample_file(sql_query, sql_query_description, text)
      - write result to file_candidate_dir/key/<file>.txt
    Keeps original behavior; adds tqdm progress and safe file handling.
    """
    os.makedirs(os.path.join(file_candidate_dir, "key"), exist_ok=True)
    for i in tqdm(sample_flist, desc="LLM extract (get_result)"):
        input_path = os.path.join(data, i, "no_title.txt")
        output_path = os.path.join(file_candidate_dir, "key", f"{i}.txt")
        try:
            with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
        except Exception as e:
            # If missing, write an empty key file and continue
            print(f"[get_result] Warning: cannot read {input_path}: {e}")
            with open(output_path, 'w', encoding='utf-8', errors='ignore') as fo:
                fo.write("")
            continue

        try:
            result = ask_sample_file(sql_query, sql_query_description, text)
        except Exception as e:
            print(f"[get_result] LLM call failed for {i}: {e}")
            result = ""

        try:
            with open(output_path, 'w', encoding='utf-8', errors='ignore') as fo:
                fo.write(result)
        except Exception as e:
            print(f"[get_result] Failed writing key file for {i}: {e}")


def ground_truth(sample_flist, attributes_list, output_csv_path, file_candidate_dir):
    """
    Build data.csv from key/<file>.txt for each file in sample_flist.

    Parameters:
      - sample_flist: list of file ids (strings)
      - attributes_list: list of attribute names (exact strings) in desired column order
      - output_csv_path: where to write the CSV (full path)
      - file_candidate_dir: base dir containing key/ folder
    Behavior follows the original code:
      - attributes_list defines columns (plus 'file')
      - parsing logic supports '[attr]' and 'attr' formats
      - ignores values that contain '[' or 'None' or 'N/A' or 'information'
    """
    # prepare dict with lists
    dic = {key: [] for key in attributes_list}
    dic['file'] = []

    key_dir = os.path.join(file_candidate_dir, "key")

    for i in tqdm(sample_flist, desc="Building ground truth (ground_truth)"):
        # initialize temporary dict with empty strings
        dic_temp = {key: [''] for key in attributes_list}
        key_file_path = os.path.join(key_dir, f"{i}.txt")

        if not os.path.isfile(key_file_path):
            # file missing -> keep all attributes empty, but still add file id
            dic['file'].append(i)
            for k in attributes_list:
                dic[k].append('')
            continue

        try:
            with open(key_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.read().split('\n')
        except Exception as e:
            print(f"[ground_truth] Warning: cannot read {key_file_path}: {e}")
            dic['file'].append(i)
            for k in attributes_list:
                dic[k].append('')
            continue

        # parse lines similar to original
        for y in lines:
            if y == '':
                continue
            # split only on the first ': '
            parts = y.split(': ', 1)
            if len(parts) == 0:
                continue
            key = parts[0].strip()
            # if key is like '[attr]' get inner attr
            if ']' in key and '[' in key:
                try:
                    key = key.split(']')[0].split('[')[-1].strip()
                except Exception:
                    key = key.strip()
            # validate
            if len(parts) < 2:
                value = ''
            else:
                value = parts[1].strip()

            # filter out 'noise' like bracket tokens or obvious non-values
            lowval = value.lower()
            if ('[' in value) or ('none' in lowval) or (value == 'N/A') or ('information' in lowval):
                value = ''

            # if key not in requested attributes, skip silently
            if key not in dic:
                continue

            # set the temp value (original code uses single value per attr)
            dic_temp[key] = [value]

        # append results to dic
        dic['file'].append(i)
        for k in attributes_list:
            val = dic_temp[k][0] if k in dic_temp else ''
            # ensure always append a string
            dic[k].append(val if val is not None else '')

    # create DataFrame with columns: file then attributes_list
    cols = ['file'] + attributes_list
    df = pd.DataFrame(dic, columns=cols)
    # write CSV
    try:
        df.to_csv(output_csv_path, index=False, encoding='utf-8')
        print(f"[ground_truth] Wrote ground truth CSV: {output_csv_path}")
    except Exception as e:
        print(f"[ground_truth] Failed to write CSV {output_csv_path}: {e}")

# ---------------------------
# LLM utilities (original prompt style)
# ---------------------------
def init_chatgpt(api_key: str):
    openai.api_key = api_key

def remove_punctuation(s: str) -> str:
    s = s.replace("```\n", "")
    s = s.replace("\n```", "")
    s = s.replace("`", "")
    s = s.replace("plaintext\n", "")
    return s

def ask_sample_file(sql_query: str, sql_query_description: str, text: str, model: str = "gpt-4o") -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": f"""
I have a text, and I need to extract specific information from text to populate a table in a database. 
If an attribute is not found, leave it empty. 
Also, provide the key sentence from the original text from which you inferred the corresponding attribute values. 
Only list the key sentence, and they must be complete and from the original text.
Below is the query and query description of the table:{sql_query, sql_query_description}
Here is the text:{text}

### Only attributes,values and key sentences without any other information.
### each attribute should be listed.
### If a value is not found, leave this value empty(e.g., [attribute1]: ).
### Format the output as follows:
### Brackets are strictly required
### Find value first then search for key sentence
[attribute1]: [value1]
Key sentence 1: [Key sentence 1]

[attribute2]: [value2]
Key sentence 1: [Key sentence 1]
        """}
    ]
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=messages,
            max_tokens=600,
            n=1,
            temperature=0.0
        )
        ans = response.choices[0].message["content"].strip()
    except Exception as e:
        print(f"LLM call failed: {e}")
        ans = ""
    return remove_punctuation(ans)


import os
import pandas as pd
from typing import List

def clean_value(v: str) -> str:
    """Clean LLM-extracted value: trim, remove placeholder tokens, collapse bracket noise."""
    if v is None:
        return ""
    v = v.strip()
    # remove surrounding brackets or stray markers
    if v.startswith('[') and ']' in v:
        # e.g., "[value]" -> value
        try:
            inner = v.split(']', 1)[0].split('[', 1)[-1]
            if inner:
                v = inner
        except Exception:
            pass
    # common "empty" tokens from LLMs
    lower = v.lower()
    if lower in ('none', 'n/a', 'na', 'information', 'not found', 'not available', 'no'):
        return ""
    # drop obviously non-informative tokens
    if any(kw in lower for kw in ["[", "]", "<", "http://", "https://"]):
        # attempt to keep meaningful parts: remove angle bracket wrappers
        v = v.replace('[', '').replace(']', '').strip()
    return v

# ---------------------------
# YAKE-like phrase extraction
# ---------------------------
def yake_like_keywords(text: str, top_k: int = 12, max_words: int = 3) -> List[str]:
    if not text or not text.strip():
        return []
    sents = sent_tokenize(text)
    cand = []
    for s in sents:
        toks = [t.lower() for t in word_tokenize(s) if t.isalpha()]
        cur = []
        for t in toks:
            if t in STOP:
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
    if not cand:
        return []
    freq = Counter(cand)
    token_counts = Counter([w for s in sents for w in word_tokenize(s.lower()) if w.isalpha()])
    scores = {}
    for phrase, f in freq.items():
        words = phrase.split()
        rar = sum((1.0 / (1 + token_counts.get(w, 0))) for w in words)
        scores[phrase] = f * rar
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [p for p, _ in top]


# ---------------------------
# WordNet expansion for single tokens
# ---------------------------
def expand_with_wordnet(terms: List[str], max_syns_per_term: int = 2) -> List[str]:
    expanded = set()
    for t in terms:
        t = t.strip().lower()
        if not t or " " in t:
            continue
        synsets = wordnet.synsets(t)
        count = 0
        for s in synsets:
            for lemma in s.lemmas():
                w = lemma.name().replace("_", " ").lower()
                if w != t:
                    expanded.add(w)
                    count += 1
                    if count >= max_syns_per_term:
                        break
            if count >= max_syns_per_term:
                break
    return list(expanded)


# ---------------------------
# CHUNK-FIRST segmentation (chunk -> sentence groups)
# ---------------------------
def chunk_then_segment(content: str, max_sentences_per_segment: int = 4) -> List[Tuple[int, int, str]]:
    """
    Return list of tuples (chunk_idx, local_seg_idx, seg_text).
    """
    if not content:
        return []
    base_chunks = content.split(CHUNK_DELIM)
    segments_with_chunk_idx = []
    for chunk_idx, chunk_text in enumerate(base_chunks):
        chunk_text = chunk_text.strip()
        if not chunk_text:
            continue
        sents = sent_tokenize(chunk_text)
        cur = []
        seg_local_idx = 0
        for s in sents:
            cur.append(s)
            if len(cur) >= max_sentences_per_segment:
                seg_text = " ".join(cur)
                segments_with_chunk_idx.append((chunk_idx, seg_local_idx, seg_text))
                seg_local_idx += 1
                cur = []
        if cur:
            seg_text = " ".join(cur)
            segments_with_chunk_idx.append((chunk_idx, seg_local_idx, seg_text))
    return segments_with_chunk_idx


# ---------------------------
# Build chunked BM25 index
# ---------------------------
def build_chunked_segment_index(file_list: List[str], file_lake_dir: str, max_sentences_per_segment: int = 4):
    segments = []
    seg_map = []  # list of (fname, chunk_idx, local_seg_idx)
    tokenized = []
    file_to_segments = defaultdict(list)  # fname -> list of (global_idx, chunk_idx, local_idx, seg_text)

    global_idx = 0
    for fname in tqdm(file_list, desc="Building chunked segments"):
        path = os.path.join(file_lake_dir, fname, "content.txt")
        try:
            content = open(path, 'r', encoding='utf-8', errors='ignore').read()
        except FileNotFoundError:
            content = ""
        segs = chunk_then_segment(content, max_sentences_per_segment=max_sentences_per_segment)
        for (chunk_idx, local_seg_idx, seg_text) in segs:
            segments.append(seg_text)
            seg_map.append((fname, chunk_idx, local_seg_idx))
            toks = [t.lower() for t in word_tokenize(seg_text) if t.isalpha()]
            tokenized.append(toks)
            file_to_segments[fname].append((global_idx, chunk_idx, local_seg_idx, seg_text))
            global_idx += 1

    bm25 = BM25Okapi(tokenized) if tokenized else None
    return segments, seg_map, tokenized, bm25, file_to_segments


# ---------------------------
# BM25 retrieval with expansion
# ---------------------------
def bm25_retrieve_segments_for_query(query_text: str, bm25: BM25Okapi, tokenized_segments: List[List[str]],
                                    top_n: int = 50, top_k_phrases: int = 16) -> List[Tuple[int, float]]:
    if not query_text or bm25 is None:
        return []
    q_toks = [t.lower() for t in word_tokenize(query_text) if t.isalpha()]
    phrases = yake_like_keywords(query_text, top_k=top_k_phrases)
    phrase_tokens = []
    for p in phrases:
        phrase_tokens.extend([t.lower() for t in word_tokenize(p) if t.isalpha()])
    wn_syns = expand_with_wordnet(q_toks, max_syns_per_term=1)
    # phrase boosting: duplicate phrase tokens once to increase BM25 weight
    final_query = q_toks + phrase_tokens + phrase_tokens + wn_syns
    if not final_query:
        return []
    scores = bm25.get_scores(final_query)
    import numpy as np
    top_idxs = np.argsort(scores)[-top_n:][::-1]
    results = [(int(i), float(scores[i])) for i in top_idxs if scores[i] > 0]
    return results


# ---------------------------
# fallbacks inside file's chunked segments
# ---------------------------
def substring_search_segments(queries: List[str], segments_for_file: List[Tuple[int, int, int, str]]) -> List[Tuple[int, float]]:
    results = []
    q_low = [q.lower() for q in queries if q and q.strip()]
    if not q_low:
        return []
    for gidx, chunk_idx, local_idx, seg_text in segments_for_file:
        seg_lower = seg_text.lower()
        for q in q_low:
            if q in seg_lower:
                results.append((gidx, 0.1))
                break
    return results

def token_overlap_search(queries: List[str], segments_for_file: List[Tuple[int, int, int, str]], top_k: int = 3) -> List[Tuple[int, float]]:
    if not queries:
        return []
    q_tokens = []
    for q in queries:
        q_tokens.extend([t.lower() for t in word_tokenize(q) if t.isalpha()])
    if not q_tokens:
        return []
    q_set = set(q_tokens)
    scores = []
    for gidx, chunk_idx, local_idx, seg_text in segments_for_file:
        seg_tokens = [t.lower() for t in word_tokenize(seg_text) if t.isalpha()]
        overlap = len(q_set.intersection(seg_tokens))
        if overlap > 0:
            scores.append((gidx, float(overlap)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


# ---------------------------
# cheap dense re-ranker helpers
# ---------------------------
def init_reranker(model_name: str = "all-MiniLM-L6-v2"):
    """Initialize and return sentence-transformers model (or None if not available)."""
    if not EMBEDDER_AVAILABLE:
        return None
    model = SentenceTransformer(model_name)
    return model

def rerank_candidates_for_queries(model, queries: List[str], candidate_texts: List[str]) -> List[float]:
    """
    Given a list of query strings and candidate_texts (small list, e.g., <= 20),
    compute similarity score for each candidate as the average (over queries) of cosine similarity.
    Returns list of floats (same length as candidate_texts).
    """
    if model is None or not candidate_texts:
        return [0.0] * len(candidate_texts)
    # Encode queries and candidates (batch)
    q_embs = model.encode(queries, convert_to_tensor=True)
    c_embs = model.encode(candidate_texts, convert_to_tensor=True)
    # cos_sim returns (num_queries x num_candidates)
    sims = util.cos_sim(q_embs, c_embs)  # tensor
    # average over queries
    avg_sims = sims.mean(dim=0).cpu().numpy().tolist()  # length num_candidates
    return avg_sims


# ---------------------------
# strict-format writer (chunk-aware)
# ---------------------------
def write_strict_candi_file_chunked(fname: str, attributes: List[str], candidate_segs: List[Tuple[int, float]],
                                    seg_map: List[Tuple[str,int,int]], segments: List[str], file_candidate_dir: str,
                                    per_attr_top_k: int = 2, max_excerpt_chars: int = 2000):
    segs_for_file = []
    for seg_idx, score in candidate_segs:
        if seg_idx < 0 or seg_idx >= len(seg_map):
            continue
        f, chunk_idx, local_idx = seg_map[seg_idx]
        if f == fname:
            segs_for_file.append((seg_idx, chunk_idx, local_idx, score))
    segs_for_file.sort(key=lambda x: x[3], reverse=True)

    out_lines = []
    for attr in attributes:
        out_lines.append(attr)
        if segs_for_file:
            chosen = segs_for_file[:per_attr_top_k]
            for seg_idx, chunk_idx, local_idx, score in chosen:
                excerpt = segments[seg_idx].replace("\n", " ").strip()
                if len(excerpt) > max_excerpt_chars:
                    excerpt = excerpt[:max_excerpt_chars] + "..."
                out_lines.append("Candidate Sentence: " + excerpt)
        else:
            out_lines.append("Candidate Sentence: ")
        out_lines.append("")  # blank line
    out_path = os.path.join(file_candidate_dir, "candi", f"{fname}.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8', errors='ignore') as fo:
        fo.write("\n".join(out_lines))


# ---------------------------
# Main pipeline with optional cheap local re-rank
# ---------------------------
def get_segment_index(OPENAI_KEY: str,
                                          sql_query: str,
                                          sql_query_description: str,
                                          file_list: List[str],
                                          file_lake_dir: str,
                                          file_candidate_dir: str,
                                          sample_n: int = 10,
                                          max_sentences_per_segment: int = 4,
                                          bm25_top_n: int = 50,
                                          per_attr_top_k: int = 2,
                                          do_dense_rerank: bool = False,
                                          rerank_top_k_candidates: int = 10,
                                          rerank_model_name: str = "all-MiniLM-L6-v2",
                                          max_excerpt_chars: int = 2000):
    """
    Parameters:
      - do_dense_rerank: if True and sentence-transformers is installed, re-rank per-attribute candidates.
      - rerank_top_k_candidates: number of top candidates (from BM25/fallbacks) to send to the re-ranker per attribute.
    """
    random.seed(42)
    init_chatgpt(OPENAI_KEY)

    # parse attributes
    lines = [l.strip() for l in sql_query_description.splitlines() if l.strip()]
    attributes = []
    for l in lines:
        if ':' in l:
            attributes.append(l.split(':', 1)[0].strip())
    if not attributes:
        raise ValueError("Could not parse attributes from sql_query_description. Provide lines like 'name:' on separate lines.")

    # ensure key files for sample
    key_dir = os.path.join(file_candidate_dir, "key")
    os.makedirs(key_dir, exist_ok=True)
    sample_list = random.sample(file_list, min(sample_n, len(file_list)))
    get_result(sql_query, sql_query_description, sample_list, file_lake_dir, file_candidate_dir)

    # 2) create data.csv using ground_truth
    ground_truth(sample_list, attributes, os.path.join(file_candidate_dir, 'data.csv'), file_candidate_dir)
    for fname in tqdm(sample_list, desc="LLM extract for sample files (ensuring key files)"):
        key_path = os.path.join(key_dir, f"{fname}.txt")
        if os.path.exists(key_path) and os.path.getsize(key_path) > 0:
            continue
        content_path = os.path.join(file_lake_dir, fname, "content.txt")
        try:
            content = open(content_path, 'r', encoding='utf-8', errors='ignore').read()
        except FileNotFoundError:
            content = ""
        key_out = ask_sample_file(sql_query, sql_query_description, content)
        with open(key_path, 'w', encoding='utf-8', errors='ignore') as fo:
            fo.write(key_out)

    # pooled attr values (fallbacks)
    pooled_attr_vals = defaultdict(list)
    available_key_files = [f[:-4] for f in os.listdir(key_dir) if f.endswith(".txt")]
    if available_key_files:
        sample_keys = random.sample(available_key_files, min(sample_n, len(available_key_files)))
        for fname in sample_keys:
            kp = os.path.join(key_dir, f"{fname}.txt")
            try:
                txt = open(kp, 'r', encoding='utf-8', errors='ignore').read()
            except FileNotFoundError:
                continue
            for line in txt.splitlines():
                if ": " not in line:
                    continue
                left, right = line.split(": ", 1)
                if "]" in left and "[" in left:
                    attr = left.split(']')[0].split('[')[-1].strip()
                else:
                    attr = left.strip()
                val = right.strip()
                if val:
                    pooled_attr_vals[attr].append(val)

    # build chunked index

    segments, seg_map, tokenized, bm25, file_to_segments = build_chunked_segment_index(file_list, file_lake_dir, max_sentences_per_segment=max_sentences_per_segment)

    # prepare reranker if requested
    reranker = None
    if do_dense_rerank:
        if not EMBEDDER_AVAILABLE:
            print("sentence-transformers not installed — skipping dense re-rank.")
            do_dense_rerank = False
        else:
            print(f"Loading reranker model '{rerank_model_name}' (this may take a moment)...")
            reranker = init_reranker(rerank_model_name)

    # ensure candi dir
    os.makedirs(os.path.join(file_candidate_dir, "candi"), exist_ok=True)

    # process each file
    for fname in tqdm(file_list, desc="Finding candidate segments (chunk-first + optional rerank)"):
        key_path = os.path.join(key_dir, f"{fname}.txt")
        per_file_parsed = defaultdict(list)
        if os.path.exists(key_path):
            txt = open(key_path, 'r', encoding='utf-8', errors='ignore').read()
            for line in txt.splitlines():
                if ": " not in line:
                    continue
                left, right = line.split(": ", 1)
                if "]" in left and "[" in left:
                    attr = left.split(']')[0].split('[')[-1].strip()
                else:
                    attr = left.strip()
                val = right.strip()
                if val:
                    per_file_parsed[attr].append(val)

        segs_for_file = file_to_segments.get(fname, [])  # list of (global_idx, chunk_idx, local_idx, seg_text)
        file_candidate_scores = {}  # seg_idx -> best_score

        # per attribute: retrieve and possibly rerank
        for attr in attributes:
            queries = per_file_parsed.get(attr, [])
            if not queries:
                queries = pooled_attr_vals.get(attr, [])
            if not queries:
                continue

            # BM25 retrieval (corpus-level)
            retrieved = []
            for q in queries:
                r = bm25_retrieve_segments_for_query(q, bm25, tokenized, top_n=bm25_top_n, top_k_phrases=16)
                retrieved.extend(r)

            # filter to this file
            in_file = [(sidx, score) for sidx, score in retrieved if seg_map[sidx][0] == fname]

            # If we have some in-file BM25 hits, use them; else fallbacks
            candidates_for_attr: List[Tuple[int, float]] = []
            if in_file:
                # keep best per seg
                best = {}
                for sidx, sc in in_file:
                    if sidx not in best or best[sidx] < sc:
                        best[sidx] = sc
                candidates_for_attr = sorted([(sidx, sc) for sidx, sc in best.items()], key=lambda x: x[1], reverse=True)
            else:
                # substring fallback
                substr_hits = substring_search_segments(queries, segs_for_file)
                if substr_hits:
                    # best per seg
                    best = {}
                    for sidx, sc in substr_hits:
                        if sidx not in best or best[sidx] < sc:
                            best[sidx] = sc
                    candidates_for_attr = sorted([(sidx, sc) for sidx, sc in best.items()], key=lambda x: x[1], reverse=True)
                else:
                    # token overlap fallback
                    tok_hits = token_overlap_search(queries, segs_for_file, top_k=per_attr_top_k)
                    if tok_hits:
                        candidates_for_attr = tok_hits
                    else:
                        # last resort: longest segments in file
                        if segs_for_file:
                            candidates_for_attr = [(gidx, len(seg_text)) for gidx, chunk_idx, local_idx, seg_text in segs_for_file]
                            candidates_for_attr.sort(key=lambda x: x[1], reverse=True)
                            candidates_for_attr = [(sidx, 0.01) for sidx, _ in candidates_for_attr[:per_attr_top_k]]
                        else:
                            candidates_for_attr = []

            # If dense re-rank enabled, take top-N candidates_for_attr and rerank by embedding similarity
            if do_dense_rerank and candidates_for_attr:
                top_cands = candidates_for_attr[:rerank_top_k_candidates]
                cand_texts = [segments[sidx] for sidx, _ in top_cands]
                # compute rerank scores: average similarity across all query strings for this attribute
                rerank_scores = rerank_candidates_for_queries(reranker, queries, cand_texts)
                # merge rerank scores back to global seg indices
                for (sidx, _), rscore in zip(top_cands, rerank_scores):
                    # prefer rerank score to previous; combine if you like (here we take rerank as primary)
                    score = float(rscore)
                    if sidx not in file_candidate_scores or file_candidate_scores[sidx] < score:
                        file_candidate_scores[sidx] = score
                # also keep other candidates_for_attr (lower confidence)
                for sidx, raw_sc in candidates_for_attr:
                    if sidx not in file_candidate_scores:
                        file_candidate_scores[sidx] = float(raw_sc)
            else:
                # no rerank -> just integrate candidates_for_attr
                for sidx, sc in candidates_for_attr:
                    if sidx not in file_candidate_scores or file_candidate_scores[sidx] < sc:
                        file_candidate_scores[sidx] = sc

        # final aggregated candidates for file (sorted)
        candidate_list = sorted([(sidx, sc) for sidx, sc in file_candidate_scores.items()], key=lambda x: x[1], reverse=True)
        # write strict-format candi file (chunk-aware)
        write_strict_candi_file_chunked(fname, attributes, candidate_list, seg_map, segments, file_candidate_dir, per_attr_top_k=per_attr_top_k, max_excerpt_chars=max_excerpt_chars)

    print("Done. Candidate files in:", os.path.join(file_candidate_dir, "candi"))


