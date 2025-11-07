import math
import re
from pathlib import Path

import pandas as pd
import requests


# ---------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------

ROOT = Path("/home/cc/zs/HecBench_CUDA")

BALANCED_CSV = ROOT / "csv" / "balanced_cuda_12k_seed42.csv"
ARGS_TXT = ROOT / "extracted_arguments.txt"

# Folder containing the selected balanced concatenated sources (CB + BB)
CB_BB_DIR = ROOT / "dataset_pruning" / "balanced_concat_12k_seed42" / "CB_and_BB"

RESULTS_CSV = ROOT / "csv" / "rq2_zero_shot_codellama7b_results.csv"

# Ollama config
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "gpt-oss:20b"


# RTX 3050 6GB Laptop GPU: best measured values (G-units)
PEAK_SP_GFLOPS = 9.686 * 1000.0        # 9.686 TFLOPS
PEAK_DP_GFLOPS = 0.154 * 1000.0        # 0.154 TFLOPS
PEAK_INT32_GIOPS = 4.687 * 1000.0      # 4.687 TOPS
MAX_BW_GBPS = 161.9055                 # GB/s

GPU_NAME = "RTX 3050 6GB Laptop GPU"


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def load_args_map(path: Path) -> dict:
    """
    Build mapping: targetName -> '[arg1 arg2 ...]' string from extracted_arguments.txt.
    """
    mapping = {}
    if not path.is_file():
        print(f"[warn] Arguments file not found: {path}")
        return mapping

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(maxsplit=1)
            target = parts[0]
            if len(parts) == 1:
                mapping[target] = "no command line arguments"
            else:
                mapping[target] = f"[{parts[1].strip()}]"
    print(f"[info] Loaded arguments for {len(mapping)} targets from {path}")
    return mapping


def make_system_prompt() -> str:
    """
    Zero-shot system message following paper wording, without in-context examples.
    """
    return (
        "You are a GPU performance analysis expert that classifies kernels into "
        "Arithmetic Intensity Roofline model categories based on their source code characteristics. "
        "The task is to provide one of the following performance boundedness classifications: "
        "Compute or Bandwidth.\n\n"
        "A kernel is considered Compute bound if its performance is primarily limited by the number "
        "of arithmetic or logic operations it performs.\n"
        "A kernel is considered Bandwidth bound if its performance is primarily limited by the rate "
        "at which data can be moved between memory and processing units.\n\n"
        "Provide only one word as the response, chosen from the set: ['Compute', 'Bandwidth']."
    )


def make_user_prompt(row, args_map: dict, source_code: str) -> str:
    """
    Build per-sample user message with hardware info, launch config, and concatenated source.
    """
    target = row["targetName"]
    kernel = row["kernelName"]

    arg_str = args_map.get(target, "no command line arguments")

    def get_int(name, default=1):
        return int(row[name]) if name in row and not pd.isna(row[name]) else default

    gx = get_int("gridDimX")
    gy = get_int("gridDimY")
    gz = get_int("gridDimZ")
    bx = get_int("blockDimX")
    by = get_int("blockDimY")
    bz = get_int("blockDimZ")

    return (
        f"Classify the CUDA kernel called {kernel} as Bandwidth or Compute bound.\n"
        f"The system it will execute on is a {GPU_NAME} with:\n"
        f"- peak single-precision performance of {PEAK_SP_GFLOPS:.3f} GFLOP/s\n"
        f"- peak double-precision performance of {PEAK_DP_GFLOPS:.3f} GFLOP/s\n"
        f"- peak integer performance of {PEAK_INT32_GIOPS:.3f} GINTOP/s\n"
        f"- max bandwidth of {MAX_BW_GBPS:.4f} GB/s\n\n"
        f"The block and grid sizes of the invoked kernel are "
        f"({bx},{by},{bz}) and ({gx},{gy},{gz}), respectively.\n"
        f"The executable running this kernel is launched with the following "
        f"command-line arguments: {arg_str}.\n\n"
        f"Below is the source code of the requested CUDA kernel and related host code:\n\n"
        f"```cuda\n{source_code}\n```"
    )


def call_ollama(system_prompt: str, user_prompt: str) -> str:
    """
    Query local Ollama server and return raw text response.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "top_p": 0.1,
        },
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
    resp.raise_for_status()
    data = resp.json()

    if "message" in data:
        return data["message"]["content"]
    if "choices" in data and data["choices"]:
        return data["choices"][0]["message"]["content"]
    return ""


def normalize_prediction(text: str) -> str:
    """
    Infer 'Compute' or 'Bandwidth' from a free-form model answer.
    Returns 'Unknown' only if there is no usable signal.
    """
    if not isinstance(text, str):
        return "Unknown"

    s = text.lower()

    # Strong phrase checks
    has_comp_bound = "compute-bound" in s or "compute bound" in s
    has_bw_bound = (
        "bandwidth-bound" in s or
        "bandwidth bound" in s or
        "memory-bound" in s or
        "memory bound" in s
    )

    if has_comp_bound and not has_bw_bound:
        return "Compute"
    if has_bw_bound and not has_comp_bound:
        return "Bandwidth"

    # Keyword scoring
    comp_keywords = [
        "compute-bound", "compute bound",
        "compute bottleneck", "compute limited", "compute-limited",
        "compute"
    ]
    bw_keywords = [
        "bandwidth-bound", "bandwidth bound",
        "memory-bound", "memory bound",
        "bandwidth bottleneck", "bandwidth limited", "bandwidth-limited",
        "memory bottleneck",
        "bandwidth"
    ]

    comp_score = sum(s.count(k) for k in comp_keywords)
    bw_score = sum(s.count(k) for k in bw_keywords)

    if comp_score > bw_score:
        return "Compute"
    if bw_score > comp_score:
        return "Bandwidth"

    # Tie-breaker: scan from the end for a compute/bandwidth-ish token
    tokens = re.findall(r"[a-zA-Z\-]+", s)
    for tok in reversed(tokens):
        t = tok.strip().lower()
        if t.startswith("comp"):
            return "Compute"
        if t.startswith("band"):
            return "Bandwidth"

    return "Unknown"


def compute_metrics(y_true, y_pred):
    """
    Compute Accuracy, macro F1, and MCC for labels in {'Compute','Bandwidth'}.
    """
    labels = ["Compute", "Bandwidth"]

    # Accuracy
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    acc = correct / len(y_true) if y_true else 0.0

    # Confusion matrix for MCC (Compute as positive)
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if p not in labels:
            if t == "Compute":
                fn += 1
            elif t == "Bandwidth":
                fp += 1
            continue

        if t == "Compute":
            if p == "Compute":
                tp += 1
            else:
                fn += 1
        elif t == "Bandwidth":
            if p == "Bandwidth":
                tn += 1
            else:
                fp += 1

    # Per-class F1
    def f1_for(label):
        tp_l = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp_l = sum(1 for t, p in zip(y_true, y_pred) if p == label and t != label)
        fn_l = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp_l / (tp_l + fp_l) if (tp_l + fp_l) > 0 else 0.0
        recall = tp_l / (tp_l + fn_l) if (tp_l + fn_l) > 0 else 0.0

        return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    f1_compute = f1_for("Compute")
    f1_bandwidth = f1_for("Bandwidth")
    macro_f1 = (f1_compute + f1_bandwidth) / 2.0

    # Matthews Correlation Coefficient
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom != 0 else 0.0

    return acc, macro_f1, mcc


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():
    if not CB_BB_DIR.is_dir():
        raise SystemExit(f"[error] CB_and_BB directory not found: {CB_BB_DIR}")

    system_prompt = make_system_prompt()
    args_map = load_args_map(ARGS_TXT)

    df = pd.read_csv(BALANCED_CSV)
    total = len(df)
    print(f"[info] Loaded balanced dataset: {total} samples from {BALANCED_CSV}")
    print(f"[info] Using concatenated sources from: {CB_BB_DIR}")
    print(f"[info] Querying Ollama model: {OLLAMA_MODEL} at {OLLAMA_URL}")

    preds = []
    raws = []

    for idx, row in df.iterrows():
        target = row["targetName"]
        # Map concat_path filename into CB_and_BB directory
        name = Path(row["concat_path"]).name
        concat_path = CB_BB_DIR / name

        if not concat_path.is_file():
            print(f"[warn] Missing concatenated file for {target}: {concat_path}")
            preds.append("Unknown")
            raws.append("")
            continue

        with concat_path.open("r", encoding="utf-8", errors="ignore") as f:
            src = f.read()

        user_prompt = make_user_prompt(row, args_map, src)

        print(f"[{idx + 1}/{total}] Querying model for target: {target} ({name})")
        raw = call_ollama(system_prompt, user_prompt)
        pred = normalize_prediction(raw)
        print(f"    predicted={pred}")

        raws.append(raw)
        preds.append(pred)

    df["pred_label"] = preds
    df["raw_response"] = raws

    # Normalize ground-truth labels from 'classification'
    def normalize_truth(x: str) -> str:
        if isinstance(x, str):
            xl = x.lower()
            if "compute" in xl:
                return "Compute"
            if "bandwidth" in xl:
                return "Bandwidth"
        return "Unknown"

    y_true = [normalize_truth(c) for c in df["classification"].tolist()]
    y_pred = preds

    acc, macro_f1, mcc = compute_metrics(y_true, y_pred)

    df.to_csv(RESULTS_CSV, index=False)

    print("\n[summary]")
    print(f"Samples: {len(df)}")
    print(f"Accuracy: {acc * 100:.2f}")
    print(f"Macro F1: {macro_f1 * 100:.2f}")
    print(f"MCC: {mcc * 100:.2f}")
    print(f"Detailed results written to: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
