import os
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


# -------------------------
# 0) Reproducibility
# -------------------------
def seed_everything(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# 1) Config
# -------------------------
@dataclass
class Config:
    data_dir: str = "./data_mnist"
    work_dir: str = "./runs/mnist_cnn"
    best_model_path: str = "./runs/mnist_cnn/best_model.pt"

    batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    num_workers: int = 0  

    seed: int = 42


cfg = Config()
Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)


# -------------------------
# 2) Model (CNN for MNIST)
# -------------------------
class MNISTCNN(nn.Module):
    """
    Input: (B,1,28,28)
    Output: (B,10) logits
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)   
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  
        self.pool = nn.MaxPool2d(2, 2)                            
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))        
        x = F.relu(self.conv2(x))        
        x = self.pool(x)                 
        x = self.dropout(x)
        x = torch.flatten(x, 1)         
        x = F.relu(self.fc1(x))          
        x = self.dropout(x)
        x = self.fc2(x)                  
        return x


# -------------------------
# 3) Train / Eval
# -------------------------
def accuracy_from_logits(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_acc = 0.0

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, y)

    n = max(1, len(loader))
    return total_loss / n, total_acc / n


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0

    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, y)

    n = max(1, len(loader))
    return total_loss / n, total_acc / n


def save_checkpoint(path, model, cfg_dict):
    torch.save({
        "model_state": model.state_dict(),
        "cfg": cfg_dict
    }, path)


def plot_history(history, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = history["epoch"]

    # Loss
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["test_loss"], label="Test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (CrossEntropy)")
    plt.title("MNIST Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Accuracy
    plt.figure()
    plt.plot(epochs, history["train_acc"], label="Train acc")
    plt.plot(epochs, history["test_acc"], label="Test acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("MNIST Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "acc_curve.png", dpi=150, bbox_inches="tight")
    plt.show()


# -------------------------
# 4) Main
# -------------------------
def main():
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = (device.type == "cuda")
    torch.backends.cudnn.benchmark = use_cuda

    print("[INFO] Device:", device)

    # MNIST normalization (standard)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    
    train_ds = datasets.MNIST(root=cfg.data_dir, train=True, download=True, transform=transform)
    test_ds  = datasets.MNIST(root=cfg.data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=use_cuda
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=use_cuda
    )

    model = MNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }

    best_test_acc = -1.0

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"[E{epoch:02d}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_checkpoint(cfg.best_model_path, model, cfg.__dict__)
            print(f"[SAVE] best_model -> {cfg.best_model_path} (test_acc={best_test_acc:.4f})")

    plot_history(history, cfg.work_dir)
    print("[INFO] Plots saved to:", cfg.work_dir)
    print("[INFO] Done. Best test acc:", best_test_acc)


if __name__ == "__main__":
    main()