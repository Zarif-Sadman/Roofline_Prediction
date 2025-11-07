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

# Balanced concatenated sources (selected CB + BB programs)
CB_BB_DIR = ROOT / "dataset_pruning" / "balanced_concat_12k_seed42" / "CB_and_BB"

# Few-shot examples (must exist)
FEW_SHOT_DIR = ROOT / "few-shot-examples"
CB_EXAMPLE_PATH = FEW_SHOT_DIR / "cuda_CB_kernel.cu"  # Compute-bound example
BB_EXAMPLE_PATH = FEW_SHOT_DIR / "cuda_BB_kernel.cu"  # Bandwidth-bound example

RESULTS_CSV = ROOT / "csv" / "rq3_few_shot_results.csv"

# Ollama config
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "mistral:7b"

# Safety cap for inlining large sources (character-based proxy)
MAX_SOURCE_CHARS = 12000

# RTX 3050 6GB Laptop GPU (best measured values, G-units)
PEAK_SP_GFLOPS = 9.686 * 1000.0
PEAK_DP_GFLOPS = 0.154 * 1000.0
PEAK_INT32_GIOPS = 4.687 * 1000.0
MAX_BW_GBPS = 161.9055

GPU_NAME = "RTX 3050 6GB Laptop GPU"


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def load_args_map(path: Path) -> dict:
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


def load_example(path: Path, label: str) -> str:
    if not path.is_file():
        raise SystemExit(f"[error] Few-shot {label} example file not found: {path}")
    return path.read_text(encoding="utf-8", errors="ignore")


def make_system_prompt() -> str:
    """
    System message matches paper text (no examples here).
    """
    return (
        "You are a GPU performance analysis expert that classifies kernels into "
        "Arithmetic Intensity Roofline model categories based on their source code characteristics. "
        "Your task is to provide one of the following performance boundedness classifications: "
        "Compute or Bandwidth.\n\n"
        "A kernel is considered Compute bound if its performance is primarily limited by the number "
        "of operations it performs, and Bandwidth bound if its performance is primarily limited by "
        "the rate at which data can be moved between memory and processing units.\n\n"
        "Provide only one word as your response, chosen from the set: ['Compute', 'Bandwidth']."
    )


def make_user_prompt(row, args_map: dict, source_code: str,
                     cb_example_src: str, bb_example_src: str) -> str:
    """
    User message follows the screenshot-style prompt:
    - Example 1: cuda_CB_kernel.cu -> Response: Compute
    - Example 2: cuda_BB_kernel.cu -> Response: Bandwidth
    - Then describes hardware, launch config, args, and target source.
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

    # Truncate long sources to keep prompt size manageable
    if len(source_code) > MAX_SOURCE_CHARS:
        source_code = source_code[:MAX_SOURCE_CHARS]

    return (
        "Examples:\n\n"
        "Example 1:\n"
        "```cuda\n"
        f"{cb_example_src}\n"
        "```\n"
        "Response: Compute\n\n"
        "Example 2:\n"
        "```cuda\n"
        f"{bb_example_src}\n"
        "```\n"
        "Response: Bandwidth\n\n"
        "Now, analyze the following source codes for the requested kernel of the specified hardware.\n"
        f"Classify the CUDA kernel called {kernel} as Bandwidth or Compute bound.\n"
        f"The system it will execute on is a {GPU_NAME} with:\n"
        f"- peak single-precision performance of {PEAK_SP_GFLOPS:.3f} GFLOP/s\n"
        f"- peak double-precision performance of {PEAK_DP_GFLOPS:.3f} GFLOP/s\n"
        f"- peak integer performance of {PEAK_INT32_GIOPS:.3f} GINTOP/s\n"
        f"- max bandwidth of {MAX_BW_GBPS:.4f} GB/s\n\n"
        f"The block and grid sizes of the invoked kernel are "
        f"({bx},{by},{bz}) and ({gx},{gy},{gz}), respectively.\n"
        f"The executable running this kernel is launched with the following "
        f"command-line arguments: {arg_str}.\n"
        "Below is the source code of the requested CUDA kernel (including relevant host code):\n"
        "```cuda\n"
        f"{source_code}\n"
        "```\n"
        "Provide only one word as the response: either 'Compute' or 'Bandwidth'."
    )


def call_ollama(system_prompt: str, user_prompt: str) -> str:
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

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[error] Ollama request failed: {e}")
        return ""

    if "message" in data:
        return data["message"]["content"]
    if "choices" in data and data["choices"]:
        return data["choices"][0]["message"]["content"]
    return ""


def normalize_prediction(text: str) -> str:
    """
    Infer 'Compute' or 'Bandwidth' from the model answer.
    """
    if not isinstance(text, str):
        return "Unknown"

    s = text.lower()

    # Strong phrase checks
    has_comp_bound = "compute-bound" in s or "compute bound" in s
    has_bw_bound = (
        "bandwidth-bound" in s or "bandwidth bound" in s or
        "memory-bound" in s or "memory bound" in s
    )

    if has_comp_bound and not has_bw_bound:
        return "Compute"
    if has_bw_bound and not has_comp_bound:
        return "Bandwidth"

    # Keyword scoring
    comp_keywords = [
        "compute-bound", "compute bound",
        "compute bottleneck", "compute limited", "compute-limited",
        "compute",
    ]
    bw_keywords = [
        "bandwidth-bound", "bandwidth bound",
        "memory-bound", "memory bound",
        "bandwidth bottleneck", "bandwidth limited", "bandwidth-limited",
        "memory bottleneck",
        "bandwidth",
    ]

    comp_score = sum(s.count(k) for k in comp_keywords)
    bw_score = sum(s.count(k) for k in bw_keywords)

    if comp_score > bw_score:
        return "Compute"
    if bw_score > comp_score:
        return "Bandwidth"

    # Tie-break: last relevant token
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
    RQ3 metrics: Accuracy, Macro F1, MCC.
    Unknown predictions count as incorrect.
    """
    labels = ["Compute", "Bandwidth"]

    # Accuracy
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    acc = correct / len(y_true) if y_true else 0.0

    # Confusion for MCC (Compute as positive)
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

    # Macro F1 across the two classes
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

    # MCC
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom != 0 else 0.0

    return acc, macro_f1, mcc


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    if not CB_BB_DIR.is_dir():
        raise SystemExit(f"[error] CB_and_BB directory not found: {CB_BB_DIR}")

    # Load few-shot examples (Example 1 = Compute, Example 2 = Bandwidth)
    cb_example_src = load_example(CB_EXAMPLE_PATH, "Compute-bound")
    bb_example_src = load_example(BB_EXAMPLE_PATH, "Bandwidth-bound")

    system_prompt = make_system_prompt()
    args_map = load_args_map(ARGS_TXT)

    df = pd.read_csv(BALANCED_CSV)
    total = len(df)

    print(f"[info] Loaded balanced dataset: {total} samples from {BALANCED_CSV}")
    print(f"[info] Using concatenated sources from: {CB_BB_DIR}")
    print(f"[info] Few-shot examples: {CB_EXAMPLE_PATH.name} -> Compute, {BB_EXAMPLE_PATH.name} -> Bandwidth")
    print(f"[info] Querying Ollama model: {OLLAMA_MODEL} at {OLLAMA_URL}")

    preds = []
    raws = []

    for idx, row in df.iterrows():
        target = row["targetName"]
        concat_name = Path(row["concat_path"]).name
        concat_path = CB_BB_DIR / concat_name

        if not concat_path.is_file():
            print(f"[warn] Missing concatenated file for {target}: {concat_path}")
            preds.append("Unknown")
            raws.append("")
            continue

        with concat_path.open("r", encoding="utf-8", errors="ignore") as f:
            src = f.read()

        user_prompt = make_user_prompt(row, args_map, src, cb_example_src, bb_example_src)

        print(f"[{idx + 1}/{total}] Querying model for target: {target} ({concat_name})")
        raw = call_ollama(system_prompt, user_prompt)
        pred = normalize_prediction(raw)
        print(f"    predicted={pred}")

        raws.append(raw)
        preds.append(pred)

    df["pred_label"] = preds
    df["raw_response"] = raws

    # Ground truth from 'classification'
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

    print("\n[summary - RQ3 few-shot]")
    print(f"Samples: {len(df)}")
    print(f"Accuracy: {acc * 100:.2f}")
    print(f"Macro F1: {macro_f1 * 100:.2f}")
    print(f"MCC: {mcc * 100:.2f}")
    print(f"Detailed results written to: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
