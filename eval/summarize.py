"""Print paper-ready numbers from eval_fixed/results_v2/<TAG>/ (or $RESULTS_DIR).

    python summarize.py --tag spark_joint
    python summarize.py --tag spark_joint --tag stage1 --tag stage2   # side by side (ASR)
"""

import argparse
import glob
import json
import os

RESULTS = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
ASR_ORDER = ["librispeech", "mls", "ljspeech", "ami", "commonvoice", "timit", "fleurs"]
PRO_COLS = [("instruction following", "IF"), ("multi", "MA"), ("music", "Music"), ("open", "OE"),
            ("sound", "Sound"), ("sound_music", "S-M"), ("sound_music_speech", "S-M-Sp"),
            ("spatial_audio", "Spa"), ("speech", "Speech"), ("music_speech", "Sp-M"),
            ("sound_speech", "Sp-S"), ("voice_chat", "Voice")]


def f2(x):
    return "--" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", required=True)
    args = ap.parse_args()

    for tag in args.tag:
        d = os.path.join(RESULTS, tag)
        print("=" * 78)
        print(f"TAG: {tag}   ({d})")
        print("=" * 78)

        asr = {}
        for p in glob.glob(os.path.join(d, "asr_*_chunk.json")):
            j = json.load(open(p))
            asr[j["set"]] = j["per_group"]
        if asr:
            print("ASR WER (%)  [long-form decoding, true audio lengths]")
            print(f"  {'set':12s} {'all':>7s} {'<=16s':>7s} {'>16s':>7s} {'utts':>6s}")
            for s in ASR_ORDER:
                if s in asr:
                    g = asr[s]
                    print(f"  {s:12s} {f2(g['all']['WER']):>7s} {f2(g.get('le16s', {}).get('WER')):>7s} "
                          f"{f2(g.get('gt16s', {}).get('WER')):>7s} {g['all']['utterances']:6d}")

        for protocol, label in (("generate", "FREE GENERATION  (comparable with published baselines)"),
                                ("score", "OPTION SCORING  (constrained decoding -- report separately)")):
            pd_ = os.path.join(d, protocol)
            if not os.path.isdir(pd_):
                continue
            print(f"--- {label} ---")
            sp = os.path.join(pd_, "benchmark_scores.json")
            if os.path.isfile(sp):
                sc = json.load(open(sp))
                if "mmau_mini" in sc:
                    m = sc["mmau_mini"]
                    print(f"MMAU test-mini  sound {f2(m.get('sound'))}  music {f2(m.get('music'))}  "
                          f"speech {f2(m.get('speech'))}  avg {f2(m.get('average'))}")
                    if "letter_match" in m:
                        lm = m["letter_match"]
                        print(f"  letter-match  sound {f2(lm.get('sound'))}  music {f2(lm.get('music'))}  "
                              f"speech {f2(lm.get('speech'))}  avg {f2(lm.get('average'))}   (Mellow's own metric)")
                if "mmau_test" in sc:
                    print(f"MMAU test       submission file: {pd_}/mmau_test_predictions.json "
                          f"(labels are not public)")
                if "mmar" in sc:
                    m = sc["mmar"]
                    order = ["sound", "music", "speech", "mix-sound-music", "mix-sound-speech",
                             "mix-music-speech", "mix-sound-music-speech"]
                    print("MMAR           " + "  ".join(f"{k.replace('mix-', '')} {f2(m.get(k))}" for k in order)
                          + f"  avg {f2(m.get('average'))}")
                    if "letter_match" in m:
                        print(f"  letter-match avg {f2(m['letter_match'].get('average'))}   (Mellow's own metric)")
                if "mmsu" in sc:
                    m = sc["mmsu"]
                    for cat in ("Perception", "Reasoning"):
                        print(f"MMSU {cat:10s} phon {f2(m.get(cat + '/Phonology'))}  sem {f2(m.get(cat + '/Semantics'))}  "
                              f"para {f2(m.get(cat + '/Paralinguistics'))}  avg {f2(m.get(cat + '/average'))}")
                    print(f"MMSU overall    {f2(m.get('overall'))}")
                if "trea" in sc:
                    m = sc["trea"]
                    print(f"TREA           count {f2(m.get('count'))}  duration {f2(m.get('duration'))}  "
                          f"order {f2(m.get('order'))}")
                for b in ("mmsu", "trea"):
                    if b in sc and sc[b].get("unresolved_answers"):
                        print(f"  note: {b}: {sc[b]['unresolved_answers']} generated answers matched no option (counted wrong)")
                for b, r in sc.items():
                    if isinstance(r, dict) and r.get("errors"):
                        print(f"  WARNING: {b} had {r['errors']} failed items")

            pro = glob.glob(os.path.join(pd_, "*_comprehensive_results.json"))
            if pro:
                j = json.load(open(pro[0]))
                cats = j["category_results"]
                vals = [(lab, 100 * cats[c]["performance_score"]) if c in cats else (lab, None)
                        for c, lab in PRO_COLS]
                print("MMAU-Pro       " + "  ".join(f"{lab} {f2(v)}" for lab, v in vals)
                      + f"  avg {f2(100 * j['evaluation_summary']['overall_weighted_performance'])}")
                print("               (OE = Qwen judge overall score /5 rescaled to %, as in the official evaluator)")
        print()


if __name__ == "__main__":
    main()
