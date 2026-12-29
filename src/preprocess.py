"""
对原始句对做分词和长度过滤，划分数据集，构建词表并保存词元 ID。
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def tokenize(text: str) -> list[str]:
    text = text.replace("\u202f", " ").replace("\xa0", " ").strip().lower()
    text = re.sub(r"([,.!?])", r" \1 ", text)
    return text.split()


def find_raw_file() -> Path:
    data_dir = ROOT / "data"
    candidates = [data_dir / "fra-eng" / "fra.txt", data_dir / "fra.txt"]
    candidates += sorted(data_dir.glob("**/fra.txt"))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("未找到 data/fra-eng/fra.txt。请先将 fra-eng.zip 解压到 data 文件夹。")


def read_pairs(path: Path, max_length: int) -> list[tuple[list[str], list[str]]]:
    pairs = []
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            # Columns: English \t French \t optional Tatoeba license metadata
            columns = line.rstrip("\r\n").split("\t")
            if len(columns) < 2:
                continue
            src, tgt = tokenize(columns[0]), tokenize(columns[1])
            if not src or not tgt:
                continue
            if len(src) + 1 <= max_length and len(tgt) + 2 <= max_length:
                pairs.append((src, tgt))
    return pairs


def build_vocab(sentences, min_freq: int) -> dict[str, int]:
    freq = Counter(tok for sent in sentences for tok in sent)
    kept = sorted((t for t, n in freq.items() if n >= min_freq), key=lambda t: (-freq[t], t))
    return {token: idx for idx, token in enumerate(SPECIAL_TOKENS + kept)}


def write_split(path, pairs, src_vocab, tgt_vocab):
    with path.open("w", encoding="utf-8") as handle:
        for src, tgt in pairs:
            record = {
                "src_tokens": src,
                "tgt_tokens": tgt,
                "src_ids": [src_vocab.get(t, src_vocab["<unk>"]) for t in src] + [src_vocab["<eos>"]],
                "tgt_ids": [tgt_vocab["<bos>"]] + [tgt_vocab.get(t, tgt_vocab["<unk>"]) for t in tgt] + [tgt_vocab["<eos>"]],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def preprocess(raw_path: Path, output_dir: Path, max_pairs=30000, max_length=20, min_freq=2, seed=42):
    if max_pairs < 10 or max_length < 4 or min_freq < 1:
        raise ValueError("max_pairs>=10, max_length>=4, min_freq>=1")
    raw_pairs = read_pairs(raw_path, max_length)
    rng = random.Random(seed)
    rng.shuffle(raw_pairs)
    pairs = raw_pairs[:max_pairs]
    if len(pairs) < 10:
        raise RuntimeError(f"有效句对不足：{len(pairs)}")
    n = len(pairs)
    n_train, n_valid = int(n * .8), int(n * .1)
    split = {
        "train": pairs[:n_train],
        "valid": pairs[n_train:n_train + n_valid],
        "test": pairs[n_train + n_valid:],
    }
    # Build both vocabularies ONLY on train data (no val/test leakage).
    src_vocab = build_vocab((src for src, _ in split["train"]), min_freq)
    tgt_vocab = build_vocab((tgt for _, tgt in split["train"]), min_freq)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in split.items():
        write_split(output_dir / f"{name}.jsonl", content, src_vocab, tgt_vocab)
    (output_dir / "vocab.json").write_text(
        json.dumps({"src": src_vocab, "tgt": tgt_vocab}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stats = {
        "source_file": str(raw_path), "max_pairs": max_pairs, "max_length": max_length,
        "min_freq": min_freq, "seed": seed,
        "train_count": len(split["train"]), "valid_count": len(split["valid"]),
        "test_count": len(split["test"]),
        "src_vocab_size": len(src_vocab), "tgt_vocab_size": len(tgt_vocab)
    }
    (output_dir / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description="英法数据预处理（不执行训练）")
    parser.add_argument("--raw", type=Path, default=None, help="原始 fra.txt 路径")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--max-pairs", type=int, default=30000)
    parser.add_argument("--max-length", type=int, default=20)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raw_path = args.raw or find_raw_file()
    stats = preprocess(raw_path, args.output, args.max_pairs, args.max_length, args.min_freq, args.seed)
    print("原始文件:", raw_path)
    print("处理样本总数:", stats["train_count"] + stats["valid_count"] + stats["test_count"])
    print("训练/验证/测试:", stats["train_count"], stats["valid_count"], stats["test_count"])
    print("英语/法语词表:", stats["src_vocab_size"], stats["tgt_vocab_size"])
    print("输出目录:", args.output)
    print("数据预处理完成。")


if __name__ == "__main__":
    main()
