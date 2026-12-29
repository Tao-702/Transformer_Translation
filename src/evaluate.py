"""
用独立测试集计算交叉熵、困惑度和 BLEU，保存指标及翻译样例。
"""
import argparse
import json
import math
from pathlib import Path
try:
    from .data import DEFAULT_DATA_DIR, load_vocab, make_loader
    from .train import epoch_loss
    from .utils import get_device, load_checkpoint, model_from_checkpoint, translate, detokenize
except ImportError:
    from data import DEFAULT_DATA_DIR, load_vocab, make_loader
    from train import epoch_loss
    from utils import get_device, load_checkpoint, model_from_checkpoint, translate, detokenize

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="评估教材版英法翻译模型")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "models/best.pt")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-bleu-samples", type=int, default=100,
                   help="0=评测全部测试句对（逐词推理可能很慢）")
    p.add_argument("--max-new-tokens", type=int, default=22)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()
    if args.max_bleu_samples < 0 or args.max_new_tokens < 1:
        p.error("max-bleu-samples>=0 且 max-new-tokens>=1")
    if not args.checkpoint.exists():
        p.error("请先训练并生成教材版 models/best.pt")
    device = get_device(args.device)
    ckpt = load_checkpoint(args.checkpoint)
    vocab = load_vocab(args.data_dir)
    if vocab != ckpt["vocab"]:
        raise ValueError("当前数据词表和 checkpoint 不同")
    model = model_from_checkpoint(ckpt, device)
    loss = epoch_loss(model, make_loader("test", args.data_dir, args.batch_size,
                                         shuffle=False), device)
    print(f"Test token cross entropy={loss:.4f}, perplexity={math.exp(min(loss,20)):.2f}")
    rows = [json.loads(line) for line in (args.data_dir / "test.jsonl")
            .read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_bleu_samples:
        rows = rows[:args.max_bleu_samples]
    try:
        from sacrebleu import corpus_bleu
        backend = "sacrebleu"
    except ImportError:
        try:
            from .metrics import simple_corpus_bleu
        except ImportError:
            from metrics import simple_corpus_bleu
        backend = "simple_bleu_fallback"
        print("未安装 sacrebleu：使用简化 BLEU，正式报告建议 pip install sacrebleu")
    hypotheses, references, details = [], [], []
    for i, row in enumerate(rows, 1):
        en = detokenize(row["src_tokens"])
        fr = detokenize(row["tgt_tokens"])
        predicted = translate(model, en, vocab, device, args.max_new_tokens)
        hypotheses.append(predicted)
        references.append(fr)
        details.append({"english": en, "reference": fr, "prediction": predicted})
        if i % 10 == 0:
            print(f"BLEU decoding: {i}/{len(rows)}", flush=True)
    if backend == "sacrebleu":
        bleu = corpus_bleu(hypotheses, [references]).score
    else:
        bleu = simple_corpus_bleu(hypotheses, references)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"epoch": ckpt["epoch"], "test_loss": loss,
               "test_perplexity": math.exp(min(loss, 20)),
               "corpus_bleu": bleu, "bleu_samples": len(rows),
               "bleu_backend": backend}
    (args.results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.results_dir / "translations.jsonl").open("w", encoding="utf-8") as f:
        for row in details:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"BLEU ({len(rows)} 句, {backend}): {bleu:.2f}")
    print("已保存 metrics.json 与 translations.jsonl")


if __name__ == "__main__":
    main()
