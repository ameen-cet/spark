"""Text normalisation and word error rate."""

import re
import string
from typing import List, Sequence, Tuple

_PUNCT_TABLE = str.maketrans("", "", string.punctuation.replace("'", ""))


def normalize_words(text: str) -> List[str]:
    text = text.lower().translate(_PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split() if text else []


def edit_distance_counts(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int]:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j - 1],
                    dp[i][j - 1],
                    dp[i - 1][j],
                )

    i, j = n, m
    subs = ins = dels = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i, j = i - 1, j - 1
            continue
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            i, j = i - 1, j - 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ins += 1
            j -= 1
        else:
            dels += 1
            i -= 1
    return subs, ins, dels


def error_rate(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> Tuple[float, int, int, int]:
    subs, ins, dels = edit_distance_counts(ref_tokens, hyp_tokens)
    denom = max(len(ref_tokens), 1)
    return (subs + ins + dels) / denom, subs, ins, dels

