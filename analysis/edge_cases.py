"""Error-analysis edge cases: how many numbers each labeling-rule question touches, and two
tables from the B3/B4 results (README 8, steps A5 and B5).

Run from the repo root after B3 (detector/train_eval.py) and B4 (analysis/stage2.py):
    python analysis/edge_cases.py

Writes to analysis/figures/:
  edge_counts.csv / .md              numbers each check below touches; all five settings, all splits
  edge_repeat_fabricated.csv / .md   test-split detector scores of fabricated numbers that repeat an
                                     earlier wrong_calc value vs other fabricated numbers, with
                                     wrong_calc, copied and computed for reference (.md: lookback_hf)
  edge_lookback_by_label.csv / .md   mean lookback ratio by label and setting (from stage2_bridge.csv)

The checks count numbers; they change no label:
  copied only via the 0.1-1% tolerance   copied, but no matching report number is within 0.1%
  copied only via a footnote marker      every report number it matches is written like "( 1 )"
  copied that also equals a gold value   copied is checked before computed, so it stays copied
  computed only via the 0.1-1% tolerance computed, but no matching gold value is within 0.1%
  fabricated repeating a wrong_calc      equal (exactly, sign ignored) to a wrong_calc number
                                         earlier in the same answer
  constant not near a calculation        rough: no arithmetic sign or word within 15 characters
  near a malformed number                rough: a comma followed by 4 digits, or by 1-2 digits and
                                         no more, within 6 characters (e.g. "$1,4151", "3,047")
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.io import load_config, read_jsonl, run_dir  # noqa: E402
from common.numbers import extract_numbers, same_value  # noqa: E402
from labels.label import gold_values  # noqa: E402

SETTINGS = ["greedy", "beam5", "temp07", "temp12", "topp09"]
DETECTORS = ["lookback", "hf", "lookback_hf", "confidence"]
NEAR = 0.001  # "within 0.1%": a match closer than this is not counted as tolerance-only
FOOTNOTE = re.compile(r"\(\s*\d{1,2}\s*\)")
ARITH = re.compile(r"[×*/÷+=]|\\times|\\div|\\frac|times|divid|multipl|\bx\b")
MALFORMED = re.compile(r"\d,\d{4}|\d,\d{1,2}(?!\d)")
CHECKS = [
    "copied only via the 0.1-1% tolerance",
    "copied only via a footnote marker",
    "copied that also equals a gold value",
    "computed only via the 0.1-1% tolerance",
    "fabricated repeating an earlier wrong_calc value",
    "constant not near a calculation (rough)",
    "near a malformed number (rough)",
]
GROUPS = ["fabricated, repeats an earlier wrong_calc value", "fabricated, other",
          "wrong_calc", "copied", "computed"]
TABLE_LABELS = ["copied", "computed", "question", "constant", "wrong_calc", "fabricated", "all"]


def repeats_wrong_calc(nums, labels):
    """For each number: fabricated and equal (exactly, sign ignored) to an earlier wrong_calc."""
    return [lab == "fabricated" and any(labels[i] == "wrong_calc" and same_value(n, nums[i], 1e-9)
                                        for i in range(k))
            for k, (n, lab) in enumerate(zip(nums, labels))]


def answer_checks(text, nums, labels, report_nums, report_texts, golds, tol):
    """The CHECKS each number of one answer meets: one set of check names per number."""
    repeat = repeats_wrong_calc(nums, labels)
    out = []
    for k, (n, lab) in enumerate(zip(nums, labels)):
        hit = set()
        if lab == "copied":
            matches = [i for i, x in enumerate(report_nums) if same_value(n, x, tol)]
            if matches and not any(same_value(n, report_nums[i], NEAR) for i in matches):
                hit.add(CHECKS[0])
            if matches and all(FOOTNOTE.fullmatch(report_texts[i].strip()) for i in matches):
                hit.add(CHECKS[1])
            if any(same_value(n, g, tol) for g in golds):
                hit.add(CHECKS[2])
        if lab == "computed":
            matches = [g for g in golds if same_value(n, g, tol)]
            if matches and not any(same_value(n, g, NEAR) for g in matches):
                hit.add(CHECKS[3])
        if repeat[k]:
            hit.add(CHECKS[4])
        if lab == "constant" and not ARITH.search(text[max(0, n.start - 15):n.end + 15]):
            hit.add(CHECKS[5])
        if MALFORMED.search(text[max(0, n.start - 6):n.end + 6]):
            hit.add(CHECKS[6])
        out.append(hit)
    return out


def load_setting(setting, gen_dir, labels_dir):
    """(answers by id, labels file records grouped by id as (line, record), in file order)."""
    answers = {r["id"]: r["answer_text"] for r in read_jsonl(gen_dir / f"answers_{setting}.jsonl")}
    by_id = defaultdict(list)
    for line, r in enumerate(read_jsonl(labels_dir / f"numbers_{setting}.jsonl")):
        by_id[r["id"]].append((line, r))
    return answers, by_id


def edge_counts(questions, gen_dir, labels_dir, tol, settings=SETTINGS):
    """(Counter of check -> numbers, Counter of label -> numbers, {(setting, line): repeat flag})."""
    counts, totals, repeat = Counter(), Counter(), {}
    report_cache = {}
    for s in settings:
        answers, by_id = load_setting(s, gen_dir, labels_dir)
        for qid, rows in by_id.items():
            q, text = questions[qid], answers[qid]
            nums = extract_numbers(text)
            if len(nums) != len(rows):
                raise ValueError(f"{s} {qid}: {len(nums)} numbers in the answer, {len(rows)} in the labels file")
            if qid not in report_cache:
                rn = extract_numbers(q["context_text"])
                report_cache[qid] = (rn, [q["context_text"][x.start:x.end] for x in rn])
            labels = [r["label"] for _, r in rows]
            hits = answer_checks(text, nums, labels, *report_cache[qid], gold_values(q), tol)
            for (line, _), lab, hit, rep in zip(rows, labels, hits, repeats_wrong_calc(nums, labels)):
                totals[lab] += 1
                counts.update(hit)
                if lab == "fabricated":
                    repeat[(s, line)] = rep
    return counts, totals, repeat


def auroc_ci(pos_scores, pos_groups, neg_scores, neg_groups, n_boot=1000, seed=0):
    """AUROC of pos vs neg, and a 95% CI from bootstrap resamples of groups (reports)."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    x = np.r_[pos_scores, neg_scores]
    g = np.r_[pos_groups, neg_groups]
    reports = np.unique(g)
    idx = {r: np.flatnonzero(g == r) for r in reports}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        take = np.concatenate([idx[r] for r in rng.choice(reports, len(reports))])
        if 0 < y[take].sum() < len(take):
            boots.append(roc_auc_score(y[take], x[take]))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return roc_auc_score(y, x), lo, hi


def repeat_table(test_scores, repeat, n_boot=1000):
    """One row per detector and group of detector/test_scores.csv rows (see GROUPS)."""
    for r in test_scores:
        if r["label"] == "fabricated":
            r["group"] = GROUPS[0] if repeat[(r["setting"], int(r["row"]))] else GROUPS[1]
        else:
            r["group"] = r["label"]
    out = []
    for det in DETECTORS:
        rows = [r for r in test_scores if r[det] != ""]
        neg = [r for r in rows if r["label"] in ("copied", "computed")]
        for group in GROUPS:
            sub = [r for r in rows if r["group"] == group]
            x = np.array([float(r[det]) for r in sub])
            q1, med, q3 = np.percentile(x, [25, 50, 75])
            row = {"detector": det, "group": group, "n": len(sub),
                   "n_reports": len({r["report"] for r in sub}),
                   "q1": q1, "median": med, "q3": q3, "mean": x.mean(),
                   "flagged": np.mean([int(r[f"{det}_flagged"]) for r in sub]),
                   "auroc_vs_copied_computed": "", "ci_low": "", "ci_high": ""}
            if group not in ("copied", "computed"):
                row["auroc_vs_copied_computed"], row["ci_low"], row["ci_high"] = auroc_ci(
                    x, [r["report"] for r in sub],
                    np.array([float(r[det]) for r in neg]), [r["report"] for r in neg], n_boot)
            out.append(row)
    return out


def lookback_table(bridge, settings=SETTINGS):
    """Mean lookback by label (rows) and setting, plus the n-weighted mean over settings."""
    cell = {(r["setting"], r["label"]): r for r in bridge}
    out = []
    for lab in TABLE_LABELS:
        row, total, n = {"label": lab}, 0.0, 0
        for s in settings:
            c = cell[(s, lab)]
            m, k = float(c["mean_lookback"]), int(c["n"])
            row[s], row[f"{s}_ci_low"], row[f"{s}_ci_high"] = m, float(c["ci_low"]), float(c["ci_high"])
            total += m * k
            n += k
        row["pooled"], row["n_pooled"] = total / n, n
        out.append(row)
    return out


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_outputs(out_dir, counts, totals, rep_rows, threshold, lb_rows, settings=SETTINGS):
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "edge_counts.csv", [{"check": c, "numbers": counts[c]} for c in CHECKS])
    md = [f"All five settings, all splits: {sum(totals.values()):,} labeled numbers. "
          "Each check counts numbers; none changes a label. (rough) = a text pattern, not a rule.", "",
          "| Check | Numbers |", "|---|---|"]
    md += [f"| {c} | {counts[c]:,} |" for c in CHECKS]
    (out_dir / "edge_counts.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    write_csv(out_dir / "edge_repeat_fabricated.csv", rep_rows)
    md = ["Test split, all five settings pooled. Score = main-task lookback_hf probability of "
          f"hallucinated; flagged = score at or above the val-tuned threshold ({threshold:.3f}). "
          "AUROC = that group vs all test copied + computed numbers; "
          "95% CI: 1,000 bootstrap resamples of reports.", "",
          "| Group | n | Median score (Q1–Q3) | Flagged | AUROC vs copied + computed (95% CI) |",
          "|---|---|---|---|---|"]
    for r in rep_rows:
        if r["detector"] != "lookback_hf":
            continue
        au = (f"{r['auroc_vs_copied_computed']:.3f} ({r['ci_low']:.3f}–{r['ci_high']:.3f})"
              if r["auroc_vs_copied_computed"] != "" else "–")
        md.append(f"| {r['group']} | {r['n']:,} | {r['median']:.2f} ({r['q1']:.2f}–{r['q3']:.2f}) "
                  f"| {100 * r['flagged']:.0f}% | {au} |")
    (out_dir / "edge_repeat_fabricated.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    write_csv(out_dir / "edge_lookback_by_label.csv", lb_rows)
    md = ["Mean lookback ratio (averaged over all 336 heads) of each number, by label and setting; "
          "all splits. Brackets: 95% CI, 1,000 bootstrap resamples of reports. "
          "Pooled = mean over all five settings' numbers.", "",
          "| Label | " + " | ".join(settings) + " | Pooled | n (pooled) |",
          "|---|" + "---|" * (len(settings) + 2)]
    for r in lb_rows:
        cells = [f"{r[s]:.3f} ({r[f'{s}_ci_low']:.3f}–{r[f'{s}_ci_high']:.3f})" for s in settings]
        md.append(f"| {r['label']} | " + " | ".join(cells) + f" | {r['pooled']:.3f} | {r['n_pooled']:,} |")
    (out_dir / "edge_lookback_by_label.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--subset", type=Path, default=ROOT / "data" / "finqa_subset.jsonl")
    ap.add_argument("--answers-dir", type=Path, help="default: gen/, or gen/<run_name>/")
    ap.add_argument("--labels-dir", type=Path, help="default: labels/, or labels/<run_name>/")
    ap.add_argument("--detector-dir", type=Path, help="default: detector/, or detector/<run_name>/")
    ap.add_argument("--out-dir", type=Path,
                    help="default: analysis/figures/, or analysis/figures/<run_name>/ "
                         "(also where stage2_bridge.csv is read from)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    args.answers_dir = args.answers_dir or run_dir(cfg, ROOT, "gen")
    args.labels_dir = args.labels_dir or run_dir(cfg, ROOT, "labels")
    args.detector_dir = args.detector_dir or run_dir(cfg, ROOT, "detector")
    args.out_dir = args.out_dir or run_dir(cfg, ROOT, "analysis/figures")
    questions = {r["id"]: r for r in read_jsonl(args.subset)}

    counts, totals, repeat = edge_counts(questions, args.answers_dir, args.labels_dir, cfg["label_tolerance"])
    rep_rows = repeat_table(read_csv(args.detector_dir / "test_scores.csv"), repeat, args.n_boot)
    threshold = next(float(r["threshold"]) for r in read_csv(args.detector_dir / "results.csv")
                     if r["task"] == "hallucinated" and r["detector"] == "lookback_hf")
    lb_rows = lookback_table(read_csv(args.out_dir / "stage2_bridge.csv"))
    write_outputs(args.out_dir, counts, totals, rep_rows, threshold, lb_rows)

    for name in ("edge_counts.md", "edge_repeat_fabricated.md", "edge_lookback_by_label.md"):
        print((args.out_dir / name).read_text(encoding="utf-8"))
    print(f"wrote edge_* tables to {args.out_dir}")


if __name__ == "__main__":
    main()
