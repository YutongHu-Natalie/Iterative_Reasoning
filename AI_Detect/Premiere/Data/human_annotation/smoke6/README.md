# Structure annotation guide (smoke6)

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
