"""ASR WER with both fixes: true audio lengths (no padding treated as audio) and
long-form decoding (clips > 16 s are split at silences into <= 16 s chunks
instead of being truncated).

Sets (select with --sets):
    librispeech  LibriSpeech test-clean           2,620 utts
    mls          MLS English FULL official test   3,769 utts (old eval: 2,341, <=16 s only)
    ljspeech     LJSpeech held-out split            524 utts (no official test split)

Output json per run: per_group WER (and sub/del/ins), overall and split into
<=16 s / >16 s utterances, plus every hypothesis.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

from tqdm import tqdm

from common import (REPO, SR, build_model, generate, load_full, logger, setup_logging,
                    split_at_silence)

# Manifests (audio path, prompt, reference). Paths are $LIBRISPEECH_ROOT/..., $MLS_ROOT/...,
# $LJSPEECH_ROOT/...; the per-utterance prompt is the one used for the paper numbers.
SETS = {
    "librispeech": (f"{REPO}/data/asr_librispeech_test_clean.json", "librispeech-asr"),
    "mls":         (f"{REPO}/data/asr_mls_english_test.json", "mls-asr"),
    "ljspeech":    (f"{REPO}/data/asr_ljspeech_heldout.json", "ljspeech-asr"),
}

from wer import error_rate, normalize_words as words  # noqa: E402


def edit_counts(ref, hyp):
    _, s, i, d = error_rate(ref, hyp)
    return s, i, d


def run_set(model, tokenizer, device, name, args):
    path, task = SETS[name]
    rows = [r for r in json.load(open(path)) if r.get("task") == task]
    if args.num_samples:
        rows = rows[: args.num_samples]
    logger.info(f"[{name}] {len(rows)} utterances from {os.path.basename(path)}")
    agg = defaultdict(lambda: dict(num=0, words=0, subs=0, ins=0, dels=0, utts=0, chunks=0))
    results = []
    for r in tqdm(rows, desc=name):
        try:
            wav = load_full(r["audio_id"])
            dur = wav.numel() / SR
            chunks = (split_at_silence(wav, args.max_chunk_s, args.min_chunk_s)
                      if args.mode == "chunk" else [wav[: int(args.max_chunk_s * SR)]])
            hyps = []
            for b in range(0, len(chunks), args.chunk_batch):
                batch = chunks[b: b + args.chunk_batch]
                hyps += generate(model, tokenizer, batch, [r["instruction"]] * len(batch),
                                 device, args.max_new_tokens)
            hyp = " ".join(h for h in hyps if h)
        except Exception as e:
            logger.error(f"[{name}] failed {r['audio_id']}: {e}")
            dur, chunks, hyp = 0.0, [], ""
        ref_w, hyp_w = words(r["output"]), words(hyp)
        s, i, d = edit_counts(ref_w, hyp_w)
        sub = "le16s" if dur <= args.max_chunk_s else "gt16s"
        for key in ("all", sub):
            a = agg[key]
            a["num"] += s + i + d; a["words"] += max(len(ref_w), 1)
            a["subs"] += s; a["ins"] += i; a["dels"] += d
            a["utts"] += 1; a["chunks"] += len(chunks)
        results.append(dict(audio_id=r["audio_id"], duration_s=round(dur, 2), n_chunks=len(chunks),
                            reference=r["output"], hypothesis=hyp,
                            wer=(s + i + d) / max(len(ref_w), 1)))
    per_group = {}
    for k, a in agg.items():
        w = max(a["words"], 1)
        per_group[k] = dict(WER=100 * a["num"] / w, sub=100 * a["subs"] / w, dele=100 * a["dels"] / w,
                            ins=100 * a["ins"] / w, utterances=a["utts"], chunks=a["chunks"],
                            words=a["words"])
        logger.info(f"[{name}] {k:5s} WER {per_group[k]['WER']:6.2f}  (utts {a['utts']}, chunks {a['chunks']})")
    return per_group, results


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", nargs="+", default=["librispeech", "mls", "ljspeech"], choices=list(SETS))
    ap.add_argument("--out_dir", default=os.environ.get("RESULTS_DIR", f"{REPO}/results"))
    ap.add_argument("--mode", choices=["chunk", "truncate"], default="chunk")
    ap.add_argument("--max_chunk_s", type=float, default=20.0)
    ap.add_argument("--min_chunk_s", type=float, default=10.0)
    ap.add_argument("--chunk_batch", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=100)
    ap.add_argument("--decoder_model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--d_out", type=int, default=576)
    ap.add_argument("--max_input_tokens", type=int, default=128)
    ap.add_argument("--num_samples", type=int, default=None)
    args = ap.parse_args()

    out_dir = os.path.join(args.out_dir, args.tag)
    setup_logging(os.path.join(out_dir, "log_asr.txt"))
    model, tokenizer, device = build_model(args.checkpoint, args.decoder_model, args.d_out,
                                           max_audio_s=args.max_chunk_s,
                                           max_input_tokens=args.max_input_tokens)
    for name in args.sets:
        t0 = time.time()
        per_group, results = run_set(model, tokenizer, device, name, args)
        out = os.path.join(out_dir, f"asr_{name}_{args.mode}.json")
        json.dump(dict(set=name, mode=args.mode, checkpoint=args.checkpoint,
                       per_group=per_group, results=results), open(out, "w"), indent=1)
        logger.info(f"[{name}] saved {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
