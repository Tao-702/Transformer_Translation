"""
读取词表和句对，按批次动态补齐，返回英文输入、法文标签及各自的有效长度。
"""

from pathlib import Path
import json
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "processed"
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


def load_vocab(data_dir=DEFAULT_DATA_DIR):
    path = Path(data_dir) / "vocab.json"
    if not path.exists():
        raise FileNotFoundError(f"找不到词表 {path}；先执行 src/preprocess.py")
    vocab = json.loads(path.read_text(encoding="utf-8"))
    for lang in ("src", "tgt"):
        for idx, token in enumerate(("<pad>", "<bos>", "<eos>", "<unk>")):
            if vocab[lang][token] != idx:
                raise ValueError(f"{lang} 词表的 {token} 必须为 ID {idx}")
    return vocab


class TranslationDataset(Dataset):
    def __init__(self, split="train", data_dir=DEFAULT_DATA_DIR):
        if split not in {"train", "valid", "test"}:
            raise ValueError("split 必须是 train/valid/test")
        path = Path(data_dir) / (split + ".jsonl")
        if not path.exists():
            raise FileNotFoundError(f"找不到数据 {path}")
        self.rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not self.rows:
            raise ValueError(f"空数据集 {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        src = row["src_ids"]
        tgt = row["tgt_ids"]
        if not src or src[-1] != EOS_ID or len(tgt) < 2 or tgt[0] != BOS_ID or tgt[-1] != EOS_ID:
            raise ValueError(f"第 {index} 行的 <bos>/<eos> 格式错误")
        # Y 与教材一致，不含 BOS、含 EOS
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt[1:], dtype=torch.long)


def collate_fn(batch):
    src, tgt = zip(*batch)
    src_valid_len = torch.tensor([len(x) for x in src], dtype=torch.long)
    tgt_valid_len = torch.tensor([len(y) for y in tgt], dtype=torch.long)
    X = pad_sequence(src, batch_first=True, padding_value=PAD_ID)
    Y = pad_sequence(tgt, batch_first=True, padding_value=PAD_ID)
    return X, src_valid_len, Y, tgt_valid_len


def make_loader(split="train", data_dir=DEFAULT_DATA_DIR, batch_size=64,
                shuffle=None, num_workers=0):
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(TranslationDataset(split, data_dir),
                      batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, collate_fn=collate_fn,
                      pin_memory=torch.cuda.is_available())
