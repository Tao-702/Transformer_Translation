"""
提供简化版语料级 BLEU，在 SacreBLEU 不可用时作为后备。
"""
from collections import Counter
import math


def simple_corpus_bleu(hypotheses, references, max_order=4):
    if len(hypotheses) != len(references):
        raise ValueError("预测与参考句数不一致")
    clipped = [0] * max_order
    total = [0] * max_order
    hyp_len = ref_len = 0
    for hyp, ref in zip(hypotheses, references):
        h, r = hyp.split(), ref.split()
        hyp_len += len(h)
        ref_len += len(r)
        for n in range(1, max_order + 1):
            hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
            rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            clipped[n - 1] += sum(min(count, rc[ng]) for ng, count in hc.items())
            total[n - 1] += sum(hc.values())
    if hyp_len == 0:
        return 0.0
    active = [i for i, amount in enumerate(total) if amount > 0]
    if not active or clipped[0] == 0:
        return 0.0
    smooth_count = 1
    precision_logs = []
    for i in active:
        if clipped[i] > 0:
            precision_logs.append(math.log(clipped[i] / total[i]))
        else:
            smooth_count *= 2
            precision_logs.append(math.log(1.0 / (smooth_count * total[i])))
    bp = min(1.0, math.exp(1 - ref_len / hyp_len))
    return 100.0 * bp * math.exp(sum(precision_logs) / len(precision_logs))
