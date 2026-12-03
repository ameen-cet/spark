"""Run the official MMAU-Pro evaluator with the NV-Embed-v2 compatibility patch."""

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nvembed_compat

EVALUATOR = os.path.join(HERE, "third_party", "evaluate_mmau_pro.py")

if __name__ == "__main__":
    nvembed_compat.apply()
    sys.argv = [EVALUATOR] + sys.argv[1:]
    runpy.run_path(EVALUATOR, run_name="__main__")
