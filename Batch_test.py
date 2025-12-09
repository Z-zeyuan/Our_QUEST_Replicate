import json
import traceback
from typing import List, Dict, Optional

from my_query_opt import run_pipeline
from my_seg_index import *
from my_doc_index import *

# ---------------------------
# Config - edit paths as needed
# ---------------------------
queries_json = "./query/my_queries.json"   # JSON file containing [{"sql_query":"...", "sql_query_description":"..."}, ...]
file_lake_dir = "./datalake/output"       # existing datalake dir
base_result_dir = "./result/batch_tests"
base_candidate_dir = "./candidate/batch_tests"

# Maximum number of queries to run (None = run all)
max_runs: Optional[int] = None

# Read OpenAI key from env (do NOT hardcode)
OPENAI_KEY = ""
# initialize chatgpt / sdk (ensure init_chatgpt is available)
init_chatgpt(OPENAI_KEY)

# ---------------------------
# Loader: JSON with sql_query and sql_query_description
# ---------------------------
def load_queries_from_json(path: str) -> List[Dict[str, str]]:
    """
    Expects a JSON file containing a list of objects with keys:
      - sql_query
      - sql_query_description
    Example:
    [
      {"sql_query": "SELECT ...", "sql_query_description": "..."},
      ...
    ]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Queries JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        arr = json.load(f)
    if not isinstance(arr, list):
        raise ValueError("Queries JSON must be a list of objects.")
    loaded = []
    for idx, obj in enumerate(arr, start=1):
        if not isinstance(obj, dict):
            raise ValueError(f"Entry at index {idx-1} is not an object.")
        if "sql_query" not in obj:
            raise ValueError(f"Entry at index {idx-1} missing 'sql_query' field.")
        # description may be empty string
        loaded.append({
            "sql_query": str(obj.get("sql_query", "")).strip(),
            "sql_query_description": str(obj.get("sql_query_description", "")).strip()
        })
    return loaded

# ---------------------------
# Helpers
# ---------------------------
def make_run_dirs(run_index: int):
    run_name = f"run_{run_index:02d}"
    result_dir = os.path.join(base_result_dir, run_name)
    candidate_dir = os.path.join(base_candidate_dir, run_name)
    intermediates_dir = os.path.join(result_dir, "intermediates")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(candidate_dir, exist_ok=True)
    os.makedirs(intermediates_dir, exist_ok=True)
    return result_dir, candidate_dir, intermediates_dir

def save_json_safe(obj, path):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        return True
    except TypeError:
        with open(path, "w", encoding="utf-8") as f:
            f.write(str(obj))
        return False

# ---------------------------
# Ensure base dirs exist
# ---------------------------
os.makedirs(file_lake_dir, exist_ok=True)
os.makedirs(base_result_dir, exist_ok=True)
os.makedirs(base_candidate_dir, exist_ok=True)

all_file_list = os.listdir(file_lake_dir)

# ---------------------------
# Main
# ---------------------------
def main():
    queries = load_queries_from_json(queries_json)
    if not queries:
        print("No queries loaded from JSON.")
        return

    if max_runs is not None:
        queries = queries[:max_runs]

    summary = []

    for i, q in enumerate(queries, start=1):
        print(f"\n=== Starting run {i} / {len(queries)} ===")
        result_dir, candidate_dir, intermediates_dir = make_run_dirs(i)

        sql_query = q["sql_query"]
        sql_query_description = q.get("sql_query_description", "")

        run_meta = {
            "run": i,
            "sql_snippet": sql_query[:400],
            "description_snippet": sql_query_description[:400],
            "result_dir": result_dir,
            "candidate_dir": candidate_dir,
            "status": "started",
            "error": None,
            "output_path": None,
            "sampled_data_path": None
        }

        try:
            # Document-level Index Construction
            print(" -> Building document index...")
            try:
                file_list = get_document_index(
                    OPENAI_KEY,
                    sql_query=sql_query,
                    sql_query_description=sql_query_description,
                    all_file_list=all_file_list,
                    file_lake_dir=file_lake_dir
                )
            except TypeError:
                # fallback if function signature differs
                file_list = get_document_index(
                    OPENAI_KEY,
                    sql_query,
                    sql_query_description,
                    all_file_list,
                    file_lake_dir
                )
            print(" -> Document-level Index Construction is done")

            # Segment-level Index Construction (optional)
            try:
                print(" -> Building segment index (if applicable)...")

                get_segment_index(OPENAI_KEY, sql_query, sql_query_description, file_list, file_lake_dir, candidate_dir)

            except Exception as e_seg:
                print("   [Warning] segment index step failed or is optional:", str(e_seg))

            # If candidate_dir/data.csv exists, copy to intermediates for safekeeping
            sampled_data_path = os.path.join(candidate_dir, "data.csv")
            if os.path.exists(sampled_data_path):
                try:
                    dst = os.path.join(intermediates_dir, "data.csv")
                    pd.read_csv(sampled_data_path).to_csv(dst, index=False)
                    run_meta["sampled_data_path"] = dst
                    print(f" -> Sampled data saved to {dst}")
                except Exception as e:
                    print("   [Warning] Could not copy sampled data:", e)

            # Run pipeline
            print(" -> Running pipeline...")
            try:
                output = run_pipeline(OPENAI_KEY, sql_query, result_dir, candidate_dir)
            except TypeError:
                # fallback if different signature
                output = run_pipeline(OPENAI_KEY, sql_query, result_dir, candidate_dir)

            # Save pipeline output
            outpath = os.path.join(result_dir, "output.json")
            saved_json_flag = save_json_safe(output, outpath)
            run_meta["output_path"] = outpath
            print(f" -> Pipeline output saved to {outpath} (json={saved_json_flag})")

            run_meta["status"] = "success"

        except Exception as e:
            tb = traceback.format_exc()
            print(f" !!! Run {i} failed: {e}\n{tb}")
            run_meta["status"] = "failed"
            run_meta["error"] = str(e)
            err_file = os.path.join(result_dir, "error.log")
            with open(err_file, "w", encoding="utf-8") as ef:
                ef.write(tb)
            print(f" -> Error logged to {err_file}")

        summary.append(run_meta)

    # Save summary
    summary_path = os.path.join(base_result_dir, "batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)

    print("\nAll runs complete. Summary saved to:", summary_path)


if __name__ == "__main__":
    main()
