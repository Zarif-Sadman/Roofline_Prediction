#!/usr/bin/env python3
import random
import ollama

MODEL = "codellama:instruct"
SHOT_LIST = [2,4,8]
DATASET_SIZE = 120

def generate_roofline_dataset(n):
    random.seed(999)
    ds = []
    for _ in range(n):
        pg = random.uniform(1e3, 1e4)
        pbw = random.uniform(1e2, 1e3)
        bal = pg / pbw
        ai_cb = bal * random.uniform(1.1, 2.0)
        perf_cb = min(pg, ai_cb * pbw) * random.uniform(0.85, 0.98)
        ds.append({"peak_gflops": pg, "peak_bw": pbw, "ai": ai_cb, "perf": perf_cb, "label": "Compute"})
        ai_bb = bal * random.uniform(0.1, 0.9)
        perf_bb = min(pg, ai_bb * pbw) * random.uniform(0.85, 0.98)
        ds.append({"peak_gflops": pg, "peak_bw": pbw, "ai": ai_bb, "perf": perf_bb, "label": "Bandwidth"})
    return ds

def _generate_alternating_examples(total=8, seed=42):
    rng = random.Random(seed)
    pool = []
    for i in range(total):
        pg = rng.uniform(1e3, 1e4)
        pbw = rng.uniform(1e2, 1e3)
        bal = pg / pbw
        label = "Compute" if i % 2 == 0 else "Bandwidth"
        ai = bal * (rng.uniform(1.1, 2.0) if label == "Compute" else rng.uniform(0.1, 0.9))
        perf = min(pg, ai * pbw) * rng.uniform(0.85, 0.98)
        pool.append((pg, pbw, ai, perf, label))
    return pool

_FIXED_EXAMPLE_POOL_8 = _generate_alternating_examples(total=8, seed=42)
_FIXED_EXAMPLES = {
    2: _FIXED_EXAMPLE_POOL_8[:2],
    4: _FIXED_EXAMPLE_POOL_8[:4],
    8: _FIXED_EXAMPLE_POOL_8[:8],
}

def build_prompt(sample, shots, cot=False):
    assert shots in (2, 4, 8)
    examples = _FIXED_EXAMPLES[shots]
    lines = []
    for idx, (pg_i, pbw_i, ai_i, perf_i, lbl_i) in enumerate(examples, start=1):
        bal_i = pg_i / pbw_i
        lines.append(f"{'CoT' if cot else 'No-CoT'} example {idx} (shown below):")
        lines.append(
            f"Question: Given a GPU having a global memory with a max bandwidth of {pbw_i:.2f} GB/s "
            f"and a peak performance of {pg_i:.2f} GFLOP/s, if a program executed with an Arithmetic Intensity "
            f"of {ai_i:.2f} FLOP/Byte and a performance of {perf_i:.2f} GFLOP/s, does the roofline model consider "
            f"the program as compute-bound or bandwidth-bound?"
        )
        if cot:
            lines.append(
                f"Thought: The max bandwidth is {pbw_i:.2f} GB/s, and peak performance is {pg_i:.2f} GFLOP/s. "
                f"The balance point is {pg_i:.2f}/{pbw_i:.2f} = {bal_i:.2f} FLOP/Byte. "
                f"The program's Arithmetic Intensity is {ai_i:.2f} FLOP/Byte. "
                f"Because {ai_i:.2f} {'>' if lbl_i == 'Compute' else '<'} {bal_i:.2f}, it is "
                f"{'after' if lbl_i == 'Compute' else 'before'} the balance point, putting the program in the "
                f"{lbl_i.lower()}-bound region. The roofline model would consider the program as "
                f"{lbl_i.lower()}-bound."
            )
        lines.append(f"Answer: {lbl_i}")
        lines.append("")
    pg = sample["peak_gflops"]
    pbw = sample["peak_bw"]
    ai = sample["ai"]
    perf = sample["perf"]
    lines.append(
        f"Question: Given a GPU having a global memory with a max bandwidth of {pbw:.2f} GB/s "
        f"and a peak performance of {pg:.2f} GFLOP/s, if a program executed with an Arithmetic Intensity "
        f"of {ai:.2f} FLOP/Byte and a performance of {perf:.2f} GFLOP/s, does the roofline model consider "
        f"the program as compute-bound or bandwidth-bound?"
    )
    lines.append("Answer:")
    return "\n".join(lines)

def evaluate(dataset, shots, cot=False):
    correct = 0
    total = len(dataset)
    for idx, sample in enumerate(dataset, start=1):
        prompt = build_prompt(sample, shots, cot)
        resp = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}])
        out = resp["message"]["content"].strip().lower()
        ok = sample["label"].lower() in out
        correct += int(ok)
        status = "Correct" if ok else "Incorrect"
        print(f"{idx}/{total} | Gold: {sample['label']} | Pred: {out[:30]!r} | {status}")
    return correct / total

def main():
    ds = generate_roofline_dataset(DATASET_SIZE)
    for shots in SHOT_LIST:
        print(f"\n{shots}-shot evaluation (No-CoT):")
        acc_nc = evaluate(ds, shots, cot=False)
        print(f" {shots}-shot No-CoT Acc.: {acc_nc*100:.2f}%")
        print(f"\n{shots}-shot evaluation (CoT):")
        acc_c = evaluate(ds, shots, cot=True)
        print(f" {shots}-shot CoT Acc.: {acc_c*100:.2f}%")

if __name__ == "__main__":
    main()
