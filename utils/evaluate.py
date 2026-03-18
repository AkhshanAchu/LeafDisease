import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)


def evaluate(model, loader, device, class_names=None, plot_cm=True):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        pbar = tqdm(loader, desc="Evaluating", leave=True)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            pbar.set_postfix(acc=100 * correct / total)

    avg_loss = total_loss / total
    accuracy = 100 * correct / total
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    precision = precision_score(all_labels, all_preds, average="macro")
    recall = recall_score(all_labels, all_preds, average="macro")
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")
    cm = confusion_matrix(all_labels, all_preds)

    print("\n================ Evaluation Results ================")
    print(f"Loss               : {avg_loss:.4f}")
    print(f"Accuracy           : {accuracy:.2f}%")
    print(f"Precision (macro)  : {precision:.4f}")
    print(f"Recall (macro)     : {recall:.4f}")
    print(f"F1-score (macro)   : {f1_macro:.4f}")
    print(f"F1-score (weighted): {f1_weighted:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    print("\nConfusion Matrix:\n")
    print(cm)

    class_acc = cm.diagonal() / cm.sum(axis=1)
    print("\nPer-Class Accuracy:")
    for i, acc in enumerate(class_acc):
        name = class_names[i] if class_names else f"Class {i}"
        print(f"{name}: {acc:.4f}")

    if plot_cm:
        plt.figure()
        plt.imshow(cm)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm,
    }
