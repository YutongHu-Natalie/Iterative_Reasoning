"""Build a blind human-annotation kit for the structure-extraction items.

For each item in the input data file this writes, under
Data/human_annotation/<name>/:
  items/NN_<slug>.md        problem + solution, verbatim (no pre-segmentation:
                            splitting into steps is part of the annotation)
  annotations/NN_<slug>.json  blank template with the extractor's schema
  README.md                 annotation guide
Model outputs are NOT included, so the annotation stays independent.

Usage: python make_annotation_kit.py --data Data/smoke6.json --name smoke6
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent

README = """# Structure annotation guide ({name})

Annotate each solution **without looking at the model outputs** in Data/structure/.

## Workflow
1. Open `items/NN_*.md` (VS Code: Cmd+Shift+V renders the math).
2. Fill in `annotations/NN_*.json` (same number). Keep valid JSON.
3. Do the **Tier A** fields first for every item, then Tier B.

## Fields

Tier A: reading only, no math expertise needed
| field | what to enter |
|---|---|
| `steps[].quote_start` | the first ~5 words of the step, copied exactly from the solution |
| `steps[].quote_end` | the last ~5 words of the step, copied exactly (same as start if very short) |
| `steps[].claim` | the step's main claim in your own short words |
| `steps[].role` | setup, assumption, calculation, deduction, theorem_application, case, verification, conclusion, other |
| `steps[].depends_on` | the earlier step_ids it uses (`[]` if only the problem's givens) |
| `techniques` | any of: direct_proof, contradiction, induction, casework, construction, invariant, extremal, counting, algebra, inequality, modular_arithmetic, parity, geometry, other |
| `subgoal_count` | number of separate things that must be shown (an "iff" = 2) |
| `case_count` | number of cases explicitly split into (0 if none) |
| `verification_present` | true if the solution explicitly checks its own answer/result |

Tier B: needs judging the math, so mark `my_confidence` honestly
| field | values |
|---|---|
| `steps[].validity` | valid, invalid, uncertain |
| `steps[].gap_severity` | none, minor (easy to fill), major (real missing argument) |
| `steps[].relevance` | necessary, supportive, irrelevant |
| `steps[].error_type` | none, algebra, arithmetic, logic, theorem_misuse, hidden_assumption, unsupported_generalization, omitted_case, notation, other |
| `cases_exhaustive` | yes, no, uncertain, not_applicable |
| `first_invalid_step` | step_id or null |
| `error_affects_conclusion` | true / false |
| `goal_coverage` | complete, partial, incorrect |
| `conclusion_established` | complete, partial, not_established, uncertain |

`my_confidence` (per step and per item): `high`, `medium`, `low`.
When you can't judge a Tier B field, use `uncertain` (or leave `null`)
rather than guessing. An honest "uncertain" is more useful than a guess.

## What counts as a step
One step = one new claim that needs its own justification. Don't split a
routine calculation into several steps, and don't merge two claims that are
justified separately. The template has one step object: copy it for each
further step and number `step_id` 1, 2, 3, ...

The solution is shown exactly as written, with no pre-splitting: how you
divide it into steps is itself one of the things being compared with the
models. The solution's own headings or numbering ("1.", "Step 2", "(3)")
are part of the original text, not a required segmentation.

## Notes
Use `notes` for anything odd: where you got stuck, suspected errors, etc.
"""


def slug(uid):
    return re.sub(r"[^A-Za-z0-9]+", "_", uid.split("|")[0].split(":")[-1]).strip("_")


def step_template(i):
    return {
        "step_id": i,
        "quote_start": "",
        "quote_end": "",
        "claim": "",
        "role": "",
        "depends_on": [],
        "validity": None,
        "gap_severity": None,
        "relevance": None,
        "error_type": None,
        "my_confidence": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Data/smoke6.json")
    ap.add_argument("--name", default="smoke6")
    ap.add_argument("--annotator", default="annotator1")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite existing annotation files (default: keep them)")
    args = ap.parse_args()

    items = json.load(open(HERE / args.data))
    out = HERE / "Data" / "human_annotation" / args.name
    (out / "items").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(README.format(name=args.name))

    index = []
    for n, it in enumerate(items, 1):
        base = f"{n:02d}_{slug(it['uid'])}"
        body = [f"# {n:02d}. {it['uid'].split('|')[0].split(':')[-1]}", "",
                f"Category: {it.get('category', '?')}  |  "
                f"annotate in `annotations/{base}.json`",
                "", "## Problem", "", it["problem"].strip(), "", "## Solution", ""]
        body += [it["solution"].strip(), ""]
        (out / "items" / f"{base}.md").write_text("\n".join(body))

        ann_path = out / "annotations" / f"{base}.json"
        if args.overwrite or not ann_path.exists():
            ann = {
                "item": base,
                "annotator": args.annotator,
                "steps": [step_template(1)],
                "techniques": [],
                "subgoal_count": None,
                "case_count": None,
                "verification_present": None,
                "cases_exhaustive": None,
                "first_invalid_step": None,
                "error_affects_conclusion": None,
                "goal_coverage": None,
                "conclusion_established": None,
                "my_confidence": None,
                "minutes_spent": None,
                "notes": "",
            }
            ann_path.write_text(json.dumps(ann, indent=2, ensure_ascii=False) + "\n")
        # Author is kept out of the item files; the key lives here only.
        index.append({"file": base, "uid": it["uid"]})

    (out / "_key_do_not_open.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {len(items)} items -> {out}")


if __name__ == "__main__":
    main()
