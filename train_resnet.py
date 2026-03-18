import torch
import torch.nn as nn

from data.loader import download_dataset, get_full_dataset, get_loaders
from models.resnet import create_resnet
from utils.train import train_model
from utils.evaluate import evaluate
from utils.metrics import count_parameters, measure_runtime

EPOCHS     = 5
BATCH_SIZE = 32
LR         = 1e-3
SAVE_PATH  = "resnet18.pt"


def main():
    download_dataset()

    dataset = get_full_dataset()
    train_loader, val_loader = get_loaders(dataset, batch_size=BATCH_SIZE)

    device      = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = len(dataset.classes)
    model       = create_resnet(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_model(model, train_loader, optimizer, criterion, device, epochs=EPOCHS)

    print("\n--- Validation ---")
    evaluate(model, val_loader, device, class_names=dataset.classes)

    count_parameters(model)
    measure_runtime(model, device="cpu")
    if torch.cuda.is_available():
        measure_runtime(model, device="cuda")

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\nModel saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()
