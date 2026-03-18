import torch
import torch.nn as nn
from tqdm import tqdm


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc="Training", leave=True)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix(loss=loss.item())
    return total_loss


def train_model(model, loader, optimizer, criterion, device, epochs=5):
    for epoch in range(epochs):
        total_loss = train_epoch(model, loader, optimizer, criterion, device)
        print(f"Epoch {epoch+1}/{epochs} | Total Loss: {total_loss:.4f}")
