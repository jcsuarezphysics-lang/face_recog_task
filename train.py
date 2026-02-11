import torch.nn.functional as F
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from model import FaceRecognitionResnet18
import dataset as db

EPOCHS = 80
DEVICE = "cuda"
INPUT_DIM = 64
BATCH_SIZE = 32
LFW_DB = "lfw_funneled"


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(inputs, labels=targets)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


def eval_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.no_grad():
            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


if "__main__" == __name__:

    train_loader, val_loader, no_classes = db.load_dataset_folder(
        db_folder=LFW_DB, batch_size=BATCH_SIZE, input_dim=INPUT_DIM
    )
    net = FaceRecognitionResnet18(nclasses=no_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # optimizer
    # optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    best_weights = None
    best_val_loss = 999
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model=net,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=DEVICE,
        )
        val_loss = eval_one_epoch(
            model=net, loader=val_loader, criterion=criterion, device=DEVICE
        )

        # just to select the best epoch
        if val_loss < best_val_loss:
            best_weights = net.state_dict().copy()
            best_val_loss = val_loss

        print(f"Epoch {epoch}: Train Loss: {train_loss}  Val Loss: {val_loss}")

    # save the best model
    torch.save(obj=best_weights, f=f"trained_model_{no_classes}.pt")
