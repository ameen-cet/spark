"""Run the official MMAU-Pro evaluator (mmau/evaluate_mmau_pro.py) unmodified, after
applying the NV-Embed-v2 transformers-4.55 compatibility patch (nvembed_compat.py).

    python run_mmau_pro_official.py mmau_pro_predictions.parquet --model_output_column model_output

Arguments are passed straight through; results are written to the current directory,
exactly as when calling the evaluator directly.
"""

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nvembed_compat  # noqa: E402

EVALUATOR = os.path.join(HERE, "third_party", "evaluate_mmau_pro.py")

if __name__ == "__main__":
    nvembed_compat.apply()
    sys.argv = [EVALUATOR] + sys.argv[1:]
    runpy.run_path(EVALUATOR, run_name="__main__")
