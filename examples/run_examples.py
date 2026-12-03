"""Run the examples in examples.json through the released checkpoints, write every
answer to outputs.json, and write examples/README.md from the answers listed in
selected.json (the answers are copied from the model output, unedited).

  python examples/run_examples.py --device cpu
  python examples/run_examples.py --examples other.json --audio_dir other_audio --out other_outputs.json --no_page
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "eval"))

MODELS = [  # (name, file, which examples): the stage-1 model only transcribes
    ("SPARK-360M stage 2 (S1-deep)", "spark-360m-s1deep-stage2.safetensors", "all"),
    ("SPARK-360M single-stage", "spark-360m-single-stage.safetensors", "all"),
    ("SPARK-360M stage 1 (ASR only)", "spark-360m-s1deep-stage1.safetensors", "asr"),
]
LICENCES = """| File | Source | Licence |
|---|---|---|
| `speech_librispeech_*` | LibriSpeech test-clean (Panayotov et al., 2015; LibriVox public-domain audiobooks) | CC BY 4.0 |
| `emotion_cremad_*` | CREMA-D (Cao et al., 2014), test clips, 48 kHz copies from the HEAR 2021 benchmark | Open Database License 1.0 / Database Contents License 1.0 |
| `sound_esc50_*` | ESC-50 (Piczak, 2015); the clip ID is in the file name; recordings from Freesound | CC BY-NC 3.0 |
| `music_nsynth_*` | NSynth test set (Engel et al., 2017); the note ID is in the file name | CC BY 4.0 |"""


def run(examples, audio_dir):
    import torch
    from common import build_model, format_mcq, generate, load_waveform
    results = []
    for name, fn, which in MODELS:
        todo = [e for e in examples if which == "all" or e["id"].startswith("asr")]
        if not todo:
            continue
        model, tok, device = build_model(os.path.join(ROOT, "checkpoints", fn),
                                         "HuggingFaceTB/SmolLM2-360M", 960)
        for ex in todo:
            choices = ex.get("choices")
            prompt = format_mcq(ex["question"], choices)[0] if choices else ex["question"]
            wav = load_waveform(os.path.join(audio_dir, ex["audio"]), 16.0)
            out = generate(model, tok, [wav], [prompt], device, 128)[0]
            results.append(dict(model=name, id=ex["id"], prompt=prompt, output=out))
            print(f"[{name}] {ex['id']}: {out}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def write_page(examples, results, selected):
    by = {(r["model"], r["id"]): r["output"] for r in results}
    show = {(s["model"], s["id"]) for s in selected}
    md = ["# Examples", "",
          "Answers of the released SPARK-360M models to openly licensed clips.[^cherry] "
          "Multiple-choice questions are asked as in the benchmarks: the question, then "
          "lettered options. The answers are the models' greedy outputs, copied unedited from "
          "`outputs.json`, which `run_examples.py` regenerates.", "",
          "Try your own audio with `infer.py` (see the main README).", ""]
    current = None
    for ex in examples:
        rows = [(name, by[(name, ex["id"])]) for name, _, _ in MODELS
                if (name, ex["id"]) in show and (name, ex["id"]) in by]
        if not rows:
            continue
        if ex["capability"] != current:
            current = ex["capability"]
            md += [f"## {current}", ""]
        q = f"*{ex['question']}*"
        if ex.get("choices"):
            q += "  \nOptions: " + ", ".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(ex["choices"]))
        md += [f"Audio: [`{ex['audio']}`](audio/{ex['audio']})  ", f"Question: {q}  ",
               f"Expected: {ex['reference']}", "", "| Model | Answer |", "|---|---|"]
        md += [f"| {n} | {o.replace('|', '/').replace(chr(10), ' ')} |" for n, o in rows]
        md.append("")
    md += ["## Audio sources", "", LICENCES, "",
           "The clips are included for non-commercial demonstration only. LibriSpeech "
           "test-clean is not in the training data. CREMA-D and FreeSound (the source "
           "of ESC-50) are training sources, so these clips may have been heard in "
           "training. NSynth is not a training source.", "",
           "[^cherry]: **These examples are cherry-picked.** We ran the models on 39 "
           "clip–question pairs (including other prompt wordings) and show only correct "
           "answers. The models also give wrong or empty answers: on short sound-event clips "
           "(ESC-50) both models often gave the same multiple-choice answer whatever the clip, "
           "so we do not show sound multiple-choice answers even when they happen to be "
           "correct; the single-stage model often returns an empty answer to open questions "
           "and to transcription requests. For accuracy, see the benchmark results and "
           "per-item predictions in `logs/`.", ""]
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--examples", default=os.path.join(HERE, "examples.json"))
    ap.add_argument("--audio_dir", default=os.path.join(HERE, "audio"))
    ap.add_argument("--out", default=os.path.join(HERE, "outputs.json"))
    ap.add_argument("--no_page", action="store_true", help="only write the outputs")
    args = ap.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    examples = json.load(open(args.examples))
    results = run(examples, args.audio_dir)
    json.dump(results, open(args.out, "w"), indent=1, ensure_ascii=False)
    if not args.no_page:
        write_page(examples, results, json.load(open(os.path.join(HERE, "selected.json"))))


if __name__ == "__main__":
    main()
