"""Build Data/balanced150.json: 150 problems x (1 human + 1 LLM proof) = 300 items.

Selection (decided 2026-11-19):
  * Pool: problems in full_data.json with both a human and an LLM solution.
  * LLM side: the solution from the newest generator available for the problem
    (RECENCY, newest first; generators are not balanced).
  * Categories balanced: PER_CAT problems per category.
  * Within a category, problems are ranked by the open-source detectors'
    mistake rate on the pair (mean over the 7 detectors in TestResult/full of
    the human and the chosen LLM proof's error rates; parse errors skipped),
    ties broken by the human proof's error rate, then problem id.

Each record keeps the full_data.json fields plus os_error_rate (that proof's
error rate) and os_pair_error_rate (the problem's ranking score).

Usage:
  python AI_Detect/Premiere/build_balanced150.py
"""
import collections
import json

from detect_common import DATA_DIR, HERE, atomic_write_json

OUT_PATH = DATA_DIR / "balanced150.json"
CATEGORIES = ["Algebra", "Geometry", "Number Theory", "Combinatorics", "Analysis"]
PER_CAT = 30
# Newest first (approximate release order).
RECENCY = ["GPT-5.5 (xhigh)", "Claude-Opus-4.6 (High)", "DeepSeek-v4-Pro (Max)", "Kimi K2.6 (Think)",
           "Gemini 3.1 Pro Preview", "GPT-5.4 (xhigh)", "GLM 5", "Qwen3.5-397b-a17b", "Step 3.5 Flash",
           "Gemini 3 Pro (preview)", "GPT-5.1 (high)", "DeepSeek-v3.2-Speciale Agent", "DeepSeek-v3.2-Speciale",
           "Gemini Deep Think 3 (12/25)", "GPT-5-Pro", "Gemini IMO Deep Think", "DeepSeek-R1-0528",
           "Qwen3-235B-A22B", "o3", "o4-mini (high)", "Gemini 2.5 Pro (best-of-32)", "Gemini 2.5 Pro (agent)",
           "Gemini 2.5 Pro", "Grok 3 Mini (high)", "Grok 3 (Think)"]
DETECTORS = ["gemma4_e4b_nothink", "gemma4_e4b_think", "qwen3_8b_nothink", "qwen3_8b_think",
             "mage", "modernbert", "roberta"]


def detector_errors():
    """{uid: error rate over the detectors that produced a parseable verdict}."""
    wrong = collections.defaultdict(list)
    for det in DETECTORS:
        with open(HERE / "TestResult" / "full" / f"{det}.json", encoding="utf-8") as f:
            for r in json.load(f)["results"]:
                if str(r["parse_error"]) != "True":
                    wrong[r["id"]].append(int(str(r["pred_AI"]) != str(r["is_ai"])))
    return {uid: sum(w) / len(w) for uid, w in wrong.items()}


def main():
    with open(DATA_DIR / "full_data.json", encoding="utf-8") as f:
        records = json.load(f)
    errors = detector_errors()

    by_problem = collections.defaultdict(lambda: {"human": [], "llm": []})
    for r in records:
        by_problem[r["problem_uid"]]["human" if str(r["is_ai"]) == "0" else "llm"].append(r)

    candidates = collections.defaultdict(list)
    for pid, sols in by_problem.items():
        if not (sols["human"] and sols["llm"]):
            continue
        human = sols["human"][0]
        llm = min(sols["llm"], key=lambda r: RECENCY.index(r["generator_model"]))
        e_h, e_l = errors[human["uid"]], errors[llm["uid"]]
        candidates[human["category"]].append(((e_h + e_l) / 2, e_h, pid, human, llm))

    out = []
    for cat in CATEGORIES:
        ranked = sorted(candidates[cat], key=lambda c: (-c[0], -c[1], c[2]))
        if len(ranked) < PER_CAT:
            raise SystemExit(f"{cat}: only {len(ranked)} problems")
        for pair_err, _, _, human, llm in ranked[:PER_CAT]:
            for r in (human, llm):
                out.append({**r, "os_error_rate": round(errors[r["uid"]], 4),
                            "os_pair_error_rate": round(pair_err, 4)})

    atomic_write_json(OUT_PATH, out)
    llm = [r for r in out if str(r["is_ai"]) != "0"]
    print(f"Wrote {len(out)} items ({len(llm)} LLM) for {len(out) // 2} problems to {OUT_PATH}")
    print("categories:", dict(collections.Counter(r["category"] for r in llm)))
    print("generators:", collections.Counter(r["generator_model"] for r in llm).most_common())


if __name__ == "__main__":
    main()
