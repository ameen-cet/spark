"""Benchmark evaluation with the audio-length fix (see common.py), under two protocols.

  --protocols generate   (default; use for comparison with published baselines)
      Free-form greedy generation from [audio][SEP][question + lettered options],
      max 50 new tokens, letter prefix stripped -- the same setup as
      speech_only/infer_mmau.py. The answer text is then scored by the benchmark's
      matcher. This is how the baselines (e.g. Mellow, LTU, GAMA) are evaluated.

  --protocols score
      Constrained decoding: every option "X. text" is ranked by its
      length-normalised log-likelihood and the best one is the answer. It can never
      produce an off-list or mis-copied answer, so it is easier; on curated_4m it
      gives +4.1 on MMAU test-mini (+9.3 on speech). Report it as a separate,
      clearly-labelled analysis, not in the same column as generation baselines.

  Audio is front-cropped to the 16 s training window in both protocols.

Benchmarks (--benchmarks):
  mmau_mini  MMAU test-mini (1,000)  official MMAU string_match
  mmau_test  MMAU test (9,000)       no public labels -> submission file only
  mmar       MMAR (1,000)            MMAU string_match, per modality
  mmsu       MMSU (5,000)            answer resolved to an option (see resolve_choice),
                                     perception/reasoning x phonology/semantics/paralinguistics
  trea       TREA count/duration/order (200 each), answer resolved to an option
  mmau_pro   MMAU-Pro (5,305)        writes a parquet; the official evaluator scores it
                                     (NV-Embed-v2 maps free text to choices, Qwen2.5-7B
                                     judges open-ended answers)

Results go to results_v2/<TAG>/<protocol>/ (override with RESULTS_DIR).
"""

import argparse
import ast
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

from common import (LETTERS, REPO, build_model, format_mcq, generate, load_waveform, logger,
                    score_options, setup_logging, strip_letter)

sys.path.insert(0, f"{REPO}/eval/third_party")
from evaluation import string_match  # noqa: E402  official MMAU matcher

# Benchmark metadata ships in data/; audio locations come from environment variables
# (see README): MMAU_ROOT, MMAR_ROOT, MMSU_DIR, MMAU_PRO_ROOT.
MMAU_DIR = f"{REPO}/data"
MMAR_META = f"{REPO}/data/MMAR-meta.json"
MMSU_GLOB = os.path.join(os.environ.get("MMSU_DIR", "MMSU"), "data", "train-*.parquet")
TREA_DIR = os.environ.get("TREA_DIR", "TREA_dataset")  # not used in the paper
MMAU_PRO_ROOT = os.environ.get("MMAU_PRO_ROOT", "MMAU-Pro")
MMAU_PRO_PARQUET = os.path.join(MMAU_PRO_ROOT, "test.parquet")
LETTER_RE = re.compile(r"^\s*\(?([A-Za-z])(?:[\.\):]|\s*$)")  # "B." "(B)" "B:" or a lone "B"


def pct(c, n):
    return 100.0 * c / n if n else 0.0


def letter_correct(raw: str, answer: str, choices) -> bool:
    """Letter-only accuracy: the leading option letter of the output ("C.", "c)",
    "(C)") names the gold option. This is Mellow's own MMAU metric
    (response.split(")")[0] == answer.split(")")[0]), generalised to both
    models' answer styles so SPARK and Mellow are scored the same way."""
    m = LETTER_RE.match(raw or "")
    stripped = [strip_letter(c).strip().lower() for c in choices]
    ans = str(answer).strip().lower()
    return bool(m) and ans in stripped and LETTERS.index(m.group(1).upper()) == stripped.index(ans)


def _letter_block(rows, key, choices_of):
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        ok = letter_correct(r.get("raw_prediction", ""), r["answer"], choices_of(r))
        g[r[key]][0] += ok; g[r[key]][1] += 1
    out = {k: pct(c, n) for k, (c, n) in g.items()}
    out["average"] = pct(sum(c for c, _ in g.values()), sum(n for _, n in g.values()))
    return out


def resolve_choice(raw: str, choices):
    """Map a free-form answer to an option index, or None.

    1. an explicit leading option letter ("B.", "(B)", "B:", or just "B") within range;
    2. otherwise MMAU's string_match against each option -- accepted only if
       exactly one option matches.
    """
    m = LETTER_RE.match(raw or "")
    if m:
        idx = LETTERS.index(m.group(1).upper())
        if idx < len(choices):
            return idx
    hits = [i for i, c in enumerate(choices) if string_match(c, raw or "", choices)]
    return hits[0] if len(hits) == 1 else None


class Answerer:
    """One MCQ answer under the selected protocol."""

    def __init__(self, model, tok, device, args):
        self.model, self.tok, self.device, self.args = model, tok, device, args
        self.errors = 0

    def __call__(self, audio, question, choices, protocol):
        """Returns dict(index|None, model_output, raw)."""
        prompt, options, stripped = format_mcq(question, choices)
        try:
            wav = load_waveform(audio, self.args.max_audio_s)
            if protocol == "score":
                s = score_options(self.model, self.tok, wav, prompt, options, self.device,
                                  self.args.score_norm)
                best = max(range(len(s)), key=s.__getitem__)
                return dict(index=best, model_output=stripped[best], raw=options[best],
                            option_scores={o: round(v, 4) for o, v in zip(options, s)})
            raw = generate(self.model, self.tok, [wav], [prompt], self.device,
                           self.args.mcq_new_tokens)[0]
            return dict(index=resolve_choice(raw, stripped), model_output=strip_letter(raw), raw=raw)
        except Exception as e:
            logger.error(f"{protocol} failed ({audio}): {e}")
            self.errors += 1
            return dict(index=None, model_output="", raw="")


# ---------------------------------------------------------------- MMAU
def run_mmau(ans, args, protocol, split):
    fn = "mmau-test-mini.json" if split == "mini" else "mmau-test.json"
    data = json.load(open(f"{MMAU_DIR}/{fn}"))[: args.num_samples]
    for r in tqdm(data, desc=f"mmau_{split}/{protocol}"):
        a = ans(r["audio_id"], r["question"], r["choices"], protocol)
        r["model_output"], r["raw_prediction"] = a["model_output"], a["raw"]
        if "option_scores" in a:
            r["option_scores"] = a["option_scores"]
    out = {"n": len(data)}
    if split == "mini":
        tasks = defaultdict(lambda: [0, 0])
        for r in data:
            ok = string_match(r["answer"], r["model_output"], r["choices"])
            tasks[r["task"]][0] += ok; tasks[r["task"]][1] += 1
        out.update({t: pct(c, n) for t, (c, n) in tasks.items()})
        out["average"] = pct(sum(c for c, _ in tasks.values()), sum(n for _, n in tasks.values()))
        out["letter_match"] = _letter_block(data, "task", lambda r: r["choices"])
    return data, out


# ---------------------------------------------------------------- MMAR
def run_mmar(ans, args, protocol):
    data = json.load(open(MMAR_META))[: args.num_samples]
    groups = defaultdict(lambda: [0, 0])
    for r in tqdm(data, desc=f"mmar/{protocol}"):
        choices = ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else r["choices"]
        a = ans(r["audio_path"], r["question"], choices, protocol)
        r["model_output"], r["raw_prediction"] = a["model_output"], a["raw"]
        ok = string_match(r["answer"], r["model_output"], choices)
        r["correct"] = bool(ok)
        groups[r["modality"]][0] += ok; groups[r["modality"]][1] += 1
    out = {m: pct(c, n) for m, (c, n) in sorted(groups.items())}
    out["average"] = pct(sum(c for c, _ in groups.values()), sum(n for _, n in groups.values()))
    out["letter_match"] = _letter_block(
        data, "modality", lambda r: ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else r["choices"])
    return data, out


# ---------------------------------------------------------------- MMSU
def run_mmsu(ans, args, protocol):
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(MMSU_GLOB))], ignore_index=True)
    if args.num_samples:
        df = df.iloc[: args.num_samples]
    preds, groups, unresolved = [], defaultdict(lambda: [0, 0]), 0
    for _, r in tqdm(df.iterrows(), total=len(df), desc=f"mmsu/{protocol}"):
        choices = [r["choice_a"], r["choice_b"], r["choice_c"], r["choice_d"]]
        gold = [strip_letter(c).strip() for c in choices].index(str(r["answer_gt"]).strip()) \
            if str(r["answer_gt"]).strip() in [strip_letter(c).strip() for c in choices] else None
        a = ans(r["audio"], r["question"], choices, protocol)
        unresolved += a["index"] is None
        ok = a["index"] is not None and a["index"] == gold
        skill = r["sub-sub-category"] if r["sub-category"] == "Linguistics" else r["sub-category"]
        for key in (f"{r['category']}/{skill}", f"{r['category']}/average", "overall"):
            groups[key][0] += ok; groups[key][1] += 1
        preds.append(dict(id=r["id"], task_name=r["task_name"], question=r["question"], choices=choices,
                          answer_gt=r["answer_gt"], raw_prediction=a["raw"], resolved_index=a["index"],
                          correct=bool(ok), category=r["category"], skill=skill))
    out = {k: pct(c, n) for k, (c, n) in sorted(groups.items())}
    out["unresolved_answers"] = unresolved
    return preds, out


# ---------------------------------------------------------------- TREA
def run_trea(ans, args, protocol):
    preds, groups, unresolved = [], defaultdict(lambda: [0, 0]), 0
    for task in ("count", "duration", "order"):
        df = pd.read_csv(f"{TREA_DIR}/{task}/{task}.csv")
        if args.num_samples:
            df = df.iloc[: args.num_samples]
        for _, r in tqdm(df.iterrows(), total=len(df), desc=f"trea_{task}/{protocol}"):
            choices = [str(r[f"option{x}"]) for x in "ABCD"]
            a = ans(r["audio_path"], r["question"], choices, protocol)
            unresolved += a["index"] is None
            ok = a["index"] is not None and "ABCD"[a["index"]] == str(r["correct"]).strip().upper()
            groups[task][0] += ok; groups[task][1] += 1
            preds.append(dict(task=task, id=int(r["id"]), question=r["question"], choices=choices,
                              correct=r["correct"], raw_prediction=a["raw"], resolved_index=a["index"],
                              is_correct=bool(ok)))
    out = {k: pct(c, n) for k, (c, n) in groups.items()}
    out["unresolved_answers"] = unresolved
    return preds, out


# ---------------------------------------------------------------- MMAU-Pro
def run_mmau_pro(ans, args, protocol, out_dir):
    df = pd.read_parquet(MMAU_PRO_PARQUET)
    if args.num_samples:
        df = df.iloc[: args.num_samples].copy()
    outputs = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc=f"mmau_pro/{protocol}"):
        paths = [os.path.join(MMAU_PRO_ROOT, p) for p in list(r["audio_path"])]
        audio = paths[0] if len(paths) == 1 else paths
        choices = [] if r["choices"] is None else [str(c) for c in list(r["choices"])]
        if r["category"] in ("open", "instruction following") or len(choices) < 2:
            try:  # always free generation for these, under either protocol
                outputs.append(generate(ans.model, ans.tok, [load_waveform(audio, args.max_audio_s)],
                                        [str(r["question"])], ans.device, args.open_new_tokens)[0])
            except Exception as e:
                logger.error(f"mmau_pro failed {r['id']}: {e}")
                ans.errors += 1
                outputs.append("")
        else:
            outputs.append(ans(audio, str(r["question"]), choices, protocol)["model_output"])
    df = df.copy()
    df["model_output"] = outputs
    path = os.path.join(out_dir, "mmau_pro_predictions.parquet")
    df.to_parquet(path)
    return path, {"n": len(df), "note": "scored by the official evaluator (run_benchmarks.sh)"}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--protocols", nargs="+", default=["generate"], choices=["generate", "score"])
    ap.add_argument("--benchmarks", nargs="+",
                    default=["mmau_mini", "mmau_test", "mmar", "mmsu", "mmau_pro"],
                    choices=["mmau_mini", "mmau_test", "mmar", "mmsu", "trea", "mmau_pro"])
    ap.add_argument("--out_dir", default=os.environ.get("RESULTS_DIR", f"{REPO}/results"))
    ap.add_argument("--max_audio_s", type=float, default=16.0)
    ap.add_argument("--score_norm", choices=["mean", "sum"], default="mean")
    ap.add_argument("--mcq_new_tokens", type=int, default=50, help="generate protocol, MCQ items")
    ap.add_argument("--open_new_tokens", type=int, default=128, help="MMAU-Pro open-ended / IF items")
    ap.add_argument("--decoder_model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--d_out", type=int, default=576)
    ap.add_argument("--max_input_tokens", type=int, default=256)
    ap.add_argument("--num_samples", type=int, default=None, help="debug: first N items per benchmark")
    args = ap.parse_args()

    base = os.path.join(args.out_dir, args.tag)
    setup_logging(os.path.join(base, "log_benchmarks.txt"))
    model, tok, device = build_model(args.checkpoint, args.decoder_model, args.d_out,
                                     max_audio_s=args.max_audio_s, max_input_tokens=args.max_input_tokens)
    ans = Answerer(model, tok, device, args)

    for protocol in args.protocols:
        out_dir = os.path.join(base, protocol)
        os.makedirs(out_dir, exist_ok=True)
        scores_path = os.path.join(out_dir, "benchmark_scores.json")
        scores = json.load(open(scores_path)) if os.path.isfile(scores_path) else {}
        for b in args.benchmarks:
            t0, ans.errors = time.time(), 0
            if b in ("mmau_mini", "mmau_test"):
                preds, res = run_mmau(ans, args, protocol, "mini" if b == "mmau_mini" else "test")
            elif b == "mmar":
                preds, res = run_mmar(ans, args, protocol)
            elif b == "mmsu":
                preds, res = run_mmsu(ans, args, protocol)
            elif b == "trea":
                preds, res = run_trea(ans, args, protocol)
            else:
                preds, res = run_mmau_pro(ans, args, protocol, out_dir)
            if b != "mmau_pro":
                json.dump(preds, open(os.path.join(out_dir, f"{b}_predictions.json"), "w"),
                          indent=1, ensure_ascii=False, default=str)
            res["errors"] = ans.errors
            res["protocol"] = protocol
            scores[b] = res
            json.dump(scores, open(scores_path, "w"), indent=2)
            logger.info(f"[{protocol}/{b}] " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                                                           for k, v in res.items()})
                        + f"  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
