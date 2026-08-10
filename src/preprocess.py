import os
import sentencepiece as spm
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from src.data import load_wikilarge

PAD_ID = 0
UNK_ID = 1
SOS_ID = 2
EOS_ID = 3

VOCAB_SIZE = 8000
MODEL_PREFIX = "checkpoints/spm_simplify"

def train_tokenizer():
    os.makedirs("checkpoints", exist_ok=True)

    wikilarge = load_wikilarge()

    corpus_path = "checkpoints/tokenizer_corpus.txt"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for row in wikilarge["train"]:
            f.write(row["source"].strip() + "\n")
            f.write(row["target"].strip() + "\n")

    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=MODEL_PREFIX,
        vocab_size=VOCAB_SIZE,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=SOS_ID,
        eos_id=EOS_ID,
    )


def load_tokenizer():
    sp = spm.SentencePieceProcessor()
    sp.load(f"{MODEL_PREFIX}.model")
    return sp

def encode(sp, text, add_eos=True):
    ids = sp.encode(text, out_type=int)
    if add_eos:
        ids = ids + [EOS_ID]
    return ids



def decode(sp, ids):
    ids = [i for i in ids if i not in (PAD_ID, SOS_ID, EOS_ID)]
    return sp.decode(ids)

class SimplificationDataset(Dataset):
    def __init__(self, hf_split, sp):
        self.data = hf_split
        self.sp = sp

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        src_ids = encode(self.sp, row["source"])
        tgt_ids = encode(self.sp, row["target"])
        return torch.tensor(src_ids), torch.tensor(tgt_ids)


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=PAD_ID)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_ID)
    return src_padded, tgt_padded

def main():
    if not os.path.exists(f"{MODEL_PREFIX}.model"):
        train_tokenizer()

    sp = load_tokenizer()
    print(f"Vocab size: {sp.get_piece_size()}")

    sample = "Adjacent counties are Marin and Mendocino."
    ids = encode(sp, sample)
    print(f"Original: {sample}")
    print(f"Token IDs: {ids}")
    print(f"Decoded back: {decode(sp, ids)}")

if __name__ == "__main__":
    main()