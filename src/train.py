import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.seed import set_seed, get_device
from src.data import load_wikilarge
from src.preprocess import load_tokenizer, SimplificationDataset, collate_fn, PAD_ID
from src.model.encoder import Encoder
from src.model.decoder import Decoder
from src.model.seq2seq import Seq2Seq


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--teacher_forcing_ratio", type=float, default=0.5)
    parser.add_argument("--subset_size", type=int, default=None,
                         help="If set, trains on only this many examples (for quick testing)")
    return parser.parse_args()


def train_one_epoch(model, dataloader, optimizer, criterion, device, teacher_forcing_ratio):
    model.train()
    total_loss = 0

    for src, tgt in dataloader:
        src, tgt = src.to(device), tgt.to(device)
        src_lengths = (src != PAD_ID).sum(dim=1).cpu()

        optimizer.zero_grad()
        outputs = model(src, src_lengths, tgt, teacher_forcing_ratio)

        outputs = outputs.reshape(-1, outputs.size(-1))
        tgt_flat = tgt.reshape(-1)

        loss = criterion(outputs, tgt_flat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    sp = load_tokenizer()
    vocab_size = sp.get_piece_size()

    wikilarge = load_wikilarge()
    train_split = wikilarge["train"]
    if args.subset_size:
        train_split = train_split.select(range(args.subset_size))

    train_dataset = SimplificationDataset(train_split, sp)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )

    encoder = Encoder(vocab_size, args.embed_dim, args.hidden_dim)
    decoder = Decoder(vocab_size, args.embed_dim, args.hidden_dim)
    model = Seq2Seq(encoder, decoder, device).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameter count: {num_params:,}")
    print(f"Training examples: {len(train_dataset)}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args.teacher_forcing_ratio
        )
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch}/{args.epochs} | Train loss: {train_loss:.4f} | Time: {epoch_time/60:.1f} min")

    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time/60:.1f} minutes")
    print(f"Hardware: {device}")
    print(f"Model parameter count: {num_params:,}")

    torch.save(model.state_dict(), "checkpoints/model.pt")
    print("Saved model to checkpoints/model.pt")



if __name__ == "__main__":
    main()