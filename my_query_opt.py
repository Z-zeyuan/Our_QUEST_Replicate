import os
import json
from tqdm import tqdm
import duckdb
import pandas as pd
from llm import init_chatgpt, ask_completion_with_retry
import re

# -----------------------
# Utilities
# -----------------------
def extract_all_attributes(sql_query: str):
    # Matches tokens like table.column or just column
    # Excludes SQL keywords and numbers
    pattern = r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)\b"

    # SQL keywords to remove (extend if needed)
    keywords = {
        'select','from','where','and','or','join','left','right','inner','outer','on','group',
        'by','order','having','as','distinct','limit','offset','union','all','not','in','is',
        'null','between','case','when','then','else','end','asc','desc'
    }

    tokens = re.findall(pattern, sql_query, flags=re.IGNORECASE)
    attributes = [t for t in tokens if t.lower() not in keywords]

    return list(dict.fromkeys(attributes))  # remove duplicates, preserve order


# -----------------------
# Candidate file parser
# -----------------------
def parse_candidate_file(path):
    attr_candidates = {}
    if not os.path.isfile(path):
        return attr_candidates
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    blocks = text.split("\n\n")
    for block in blocks:
        lines = block.strip().splitlines()
        if not lines:
            continue
        attr = lines[0].strip()
        sentences = []
        for ln in lines[1:]:
            ln = ln.strip()
            if ln.lower().startswith("candidate sentence:"):
                sentences.append(ln.split(":",1)[1].strip())
            elif len(ln) > 3:
                sentences.append(ln)
        attr_candidates[attr] = sentences
    return attr_candidates


# -----------------------
# Convert candidate sentences -> LLM JSON
# -----------------------
def ask_attributes_json(attributes, attr_candidates, model="gpt-4.1-mini"):
    parts = []
    for a in attributes:
        sents = attr_candidates.get(a, [])
        joined = " ".join(sents[:5]) if sents else ""
        parts.append(f"{a}: {joined}")
    payload_text = "\n".join(parts)
    attr_list_str = json.dumps(attributes, ensure_ascii=False)
    messages = [
        {"role": "system", "content": "You are a helpful assistant that returns JSON only."},
        {"role": "user", "content": f"""
Extract attributes from candidate sentences, return JSON only.

Attributes: {attr_list_str}
Candidate sentences (grouped by attribute):
{payload_text}

Return JSON:
{{ "attributes": {{ "attr_name_1": value_or_null, ... }} }}

- Missing/unknown: null
- Numeric values: numbers
- Textual: string
- Return valid JSON only
"""}
    ]
    raw, tokencount = ask_completion_with_retry(messages, model=model, max_tokens=800, temperature=0)
    # The LLM sometimes returns JSON with surrounding text. Try to extract JSON substring.
    if raw is None:
        return None
    raw = raw.strip()
    # attempt direct load
    try:
        return json.loads(raw), tokencount
    except Exception:
        # try to find first "{" and last "}" and parse substring
        first = raw.find("{")
        last = raw.rfind("}")
        if first != -1 and last != -1 and last > first:
            try:
                return json.loads(raw[first:last+1]) , tokencount
            except Exception:
                return None
        return None


# -----------------------
# Numeric parsing helpers
# -----------------------
def try_parse_number_token(token: str):
    """Try to parse a single string token to int/float. Returns int/float or None."""
    if token is None:
        return None
    if isinstance(token, (int, float)):
        return token
    s = str(token).strip()
    if s == "":
        return None
    # normalize common null tokens
    if s.lower() in {"none", "null", "nan", "n/a", "na"}:
        return None
    # remove parentheses around negative numbers like (123) -> -123
    if re.match(r'^\(.+\)$', s):
        inside = s[1:-1].strip()
        parsed = try_parse_number_token(inside)
        if parsed is not None and isinstance(parsed, (int, float)):
            return -parsed
    # remove currency symbols, percent sign, spaces, thousands separators, and words
    cleaned = re.sub(r'[^\d\.\-+eE]', '', s)
    if cleaned == "":
        return None
    try:
        num = float(cleaned)
        # return int if it's an integer value
        if num.is_integer():
            return int(num)
        return num
    except Exception:
        return None


def _clean_and_parse_numeric_series(series: pd.Series) -> pd.Series:
    """Return a numeric series where parseable values are floats/ints and others -> NaN.
       Does not mutate the original series.
    """
    s = series.fillna("").astype(str).str.strip()
    # normalize common 'null' tokens to empty
    s = s.replace({'None': '', 'none': '', 'NULL': '', 'null': '', 'NaN': ''})
    # Remove thousands separators and currency/percent symbols etc.
    cleaned = s.str.replace(r'[^\d\.\-+eE]', '', regex=True)
    numeric = pd.to_numeric(cleaned, errors='coerce')
    return numeric


# -----------------------
# Apply SQL on dataframe (DuckDB preferred)
# -----------------------
def apply_sql_on_dataframe(sql_query: str, df: pd.DataFrame, table_name: str = "university_data", result_dir: str = "./", out_name: str = "out.csv"):
    """
    Execute sql_query against `df` as table `table_name`.
    Prefer duckdb if available; fall back to sqlite3.
    Writes result CSV to result_dir/out_name and returns the result DataFrame.
    """
    os.makedirs(result_dir, exist_ok=True)

    # duckdb approach: register the dataframe and run the query
    con = duckdb.connect(database=':memory:')
    try:
        con.register(table_name, df)
        res_df = con.execute(sql_query).df()
    finally:
        # unregister and close
        try:
            con.unregister(table_name)
        except Exception:
            pass
        con.close()
    out_path = os.path.join(result_dir, out_name)
    res_df.to_csv(out_path, index=False)
    return res_df


# -----------------------
# Main pipeline
# -----------------------
def run_pipeline(OPENAI_KEY, sql_query, result_dir, file_candidate_dir, model="gpt-4.1-mini", numeric_threshold: float = 0.5):
    """
    numeric_threshold: fraction (0..1). If >= threshold of a column's values parse as numeric,
                       the column will be coerced to numeric and non-parseable entries set to NaN.
    """
    init_chatgpt(OPENAI_KEY)
    os.makedirs(result_dir, exist_ok=True)
    raw_dir = os.path.join(file_candidate_dir, "raw_json")
    os.makedirs(raw_dir, exist_ok=True)

    select_attributes = extract_all_attributes(sql_query)
    total_token = 0
    # Process candidate files
    candi_dir = os.path.join(file_candidate_dir, "candi")
    if not os.path.isdir(candi_dir):
        raise FileNotFoundError(f"Candidate directory not found: {candi_dir}")
    file_names = sorted([f[:-4] for f in os.listdir(candi_dir) if f.endswith(".txt")])
    rows = []

    for fname in tqdm(file_names):
        cpath = os.path.join(candi_dir, f"{fname}.txt")
        attr_candidates = parse_candidate_file(cpath)
        parsed_json, token_use = ask_attributes_json(select_attributes, attr_candidates, model=model)
        total_token += token_use
        raw_save = os.path.join(raw_dir, f"{fname}_raw.txt")
        json_save = os.path.join(raw_dir, f"{fname}.json")
        if parsed_json is None:
            with open(raw_save, 'w', encoding='utf-8') as fo:
                fo.write("NO_VALID_JSON_RETURNED")
            attrs_dict = {a: None for a in select_attributes}
        else:
            # Save raw and pretty json
            try:
                with open(raw_save, 'w', encoding='utf-8') as fo:
                    fo.write(json.dumps(parsed_json, ensure_ascii=False))
                with open(json_save, 'w', encoding='utf-8') as fo:
                    fo.write(json.dumps(parsed_json, ensure_ascii=False, indent=2))
            except Exception:
                # if saving fails, continue but keep parsed_json in-memory
                pass

            # Build attribute dict with robust numeric parsing where possible
            attrs_dict = {}
            for a in select_attributes:
                v = None
                # Defensive: parsed_json may be not in expected shape
                try:
                    v = parsed_json.get("attributes", {}).get(a)
                except Exception:
                    # fall back if parsed_json is a flat mapping
                    try:
                        v = parsed_json.get(a)
                    except Exception:
                        v = None

                parsed_num = try_parse_number_token(v) if v is not None else None
                # If we can parse a number, use it; otherwise keep original (string or None)
                if parsed_num is not None:
                    attrs_dict[a] = parsed_num
                else:
                    # normalize explicit null-like string to None
                    if isinstance(v, str) and v.strip().lower() in {"none", "null", "", "nan", "n/a"}:
                        attrs_dict[a] = None
                    else:
                        attrs_dict[a] = v
        row = {"file": fname}
        row.update(attrs_dict)
        rows.append(row)

    # Build DataFrame
    df_all = pd.DataFrame(rows)
    print(total_token)
    # ---------- automatic numeric coercion (threshold-controlled) ----------
    coerced_columns = []
    summary = []
    for col in df_all.columns:
        if col == "file":
            continue
        numeric_series = _clean_and_parse_numeric_series(df_all[col])
        num_non_na = numeric_series.notna().sum()
        total = len(numeric_series)
        fraction_numeric = (num_non_na / total) if total > 0 else 0.0

        if fraction_numeric >= numeric_threshold:
            # Replace column with numeric series. Non-parseable entries become NaN.
            df_all[col] = numeric_series
            coerced_columns.append(col)
            summary.append((col, fraction_numeric, "COERCED -> numeric"))
        else:
            summary.append((col, fraction_numeric, "LEFT AS TEXT"))

    # Print brief summary for debugging
    print("Numeric-coercion summary (threshold = {:.0%}):".format(numeric_threshold))
    for col, frac, status in summary:
        print(f"  - {col}: {frac:.3f} => {status}")
    if coerced_columns:
        print("Columns coerced to numeric:", coerced_columns)
    else:
        print("No columns coerced to numeric.")

    os.makedirs(result_dir, exist_ok=True)
    df_all.to_csv(os.path.join(result_dir, "all_extracted.csv"), index=False)
    print("Saved all_extracted.csv")

    # Apply SQL query using duckdb
    out_df = apply_sql_on_dataframe(sql_query, df_all, table_name="university_data", result_dir=result_dir,
                                    out_name="out.csv")

    print("Saved out.csv")
    return df_all, out_df


