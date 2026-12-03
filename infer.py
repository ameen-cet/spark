"""Answer a question about one audio file with a SPARK checkpoint."""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "eval"))
from common import build_model, format_mcq, generate, load_waveform


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--choices", nargs="*", default=None, help="options for a multiple-choice question")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--decoder_model", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--d_out", type=int, default=960)
    args = ap.parse_args()

    model, tok, device = build_model(args.checkpoint, args.decoder_model, args.d_out)
    prompt = format_mcq(args.question, args.choices)[0] if args.choices else args.question
    wav = load_waveform(args.audio, 16.0)
    print(generate(model, tok, [wav], [prompt], device, args.max_new_tokens)[0])


if __name__ == "__main__":
    main()
