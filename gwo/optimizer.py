import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from models.mlp import MLP

HIDDEN_DIM   = 128
NUM_LAYERS   = 2
EPOCHS       = 30
LR           = 1e-3
BATCH_SIZE   = 64
LAMBDA_DIM   = 0.3
MIN_FEATURES = 5

N_WOLVES     = 20
N_ITERATIONS = 30


def _make_loaders(X_tr, y_tr, X_v, y_v, mask):
    idx = np.where(mask)[0]
    Xt = torch.tensor(X_tr[:, idx], dtype=torch.float32)
    Xv = torch.tensor(X_v[:, idx],  dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    yv = torch.tensor(y_v,  dtype=torch.long)
    tr_loader = DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=True)
    vl_loader = DataLoader(TensorDataset(Xv, yv), batch_size=BATCH_SIZE)
    return tr_loader, vl_loader, len(idx)


def _train_and_eval(mask, X_train, y_train, X_val, y_val, num_classes, device):
    if int(mask.sum()) < MIN_FEATURES:
        return 1e6, 0.0

    tr_loader, vl_loader, in_dim = _make_loaders(X_train, y_train, X_val, y_val, mask)

    model     = MLP(in_dim, num_classes, HIDDEN_DIM, NUM_LAYERS).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in vl_loader:
            xb, yb = xb.to(device), yb.to(device)
            out         = model(xb)
            total_loss += criterion(out, yb).item() * len(yb)
            correct    += (out.argmax(1) == yb).sum().item()
            total      += len(yb)

    return total_loss / total, correct / total


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _fitness(position, X_train, y_train, X_val, y_val, num_classes, total_features, device):
    mask     = (_sigmoid(position) > 0.5).astype(bool)
    val_loss, val_acc = _train_and_eval(mask, X_train, y_train, X_val, y_val, num_classes, device)
    penalty  = LAMBDA_DIM * (mask.sum() / total_features)
    return val_loss + penalty, val_acc, mask


def run_gwo(features_path, save_path="gwo_selected_model.pt", plot_path="gwo_results.png"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data           = torch.load(features_path)
    X_all          = data["features"].numpy()
    y_all          = data["labels"].numpy()
    num_classes    = len(np.unique(y_all))
    total_features = X_all.shape[1]

    print(f"Original Feature Dim : {total_features}")
    print(f"Num Classes          : {num_classes}")
    print(f"Samples              : {X_all.shape[0]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.15, random_state=42, stratify=y_all
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    print("\n" + "="*50)
    print("Starting GWO Feature Selection")
    print("="*50)

    rng       = np.random.default_rng(42)
    positions = rng.uniform(-4, 4, (N_WOLVES, total_features))

    alpha_pos, alpha_score, alpha_acc, alpha_mask = None, np.inf, 0.0, None
    beta_pos,  beta_score,  beta_acc,  beta_mask  = None, np.inf, 0.0, None
    delta_pos, delta_score, delta_acc, delta_mask = None, np.inf, 0.0, None

    history_score, history_acc, history_ndim = [], [], []

    for iteration in range(N_ITERATIONS):
        a = 2.0 * (1 - iteration / N_ITERATIONS)

        for i in range(N_WOLVES):
            score, acc, mask = _fitness(
                positions[i], X_train, y_train, X_val, y_val,
                num_classes, total_features, device
            )
            if score < alpha_score:
                delta_pos, delta_score, delta_acc, delta_mask = beta_pos, beta_score, beta_acc, beta_mask
                beta_pos,  beta_score,  beta_acc,  beta_mask  = alpha_pos, alpha_score, alpha_acc, alpha_mask
                alpha_pos, alpha_score, alpha_acc, alpha_mask = positions[i].copy(), score, acc, mask.copy()
            elif score < beta_score:
                delta_pos, delta_score, delta_acc, delta_mask = beta_pos, beta_score, beta_acc, beta_mask
                beta_pos,  beta_score,  beta_acc,  beta_mask  = positions[i].copy(), score, acc, mask.copy()
            elif score < delta_score:
                delta_pos, delta_score, delta_acc, delta_mask = positions[i].copy(), score, acc, mask.copy()

        for i in range(N_WOLVES):
            r1, r2 = rng.random(total_features), rng.random(total_features)
            A1 = 2 * a * r1 - a;  C1 = 2 * rng.random(total_features)
            D_alpha = np.abs(C1 * alpha_pos - positions[i])
            X1 = alpha_pos - A1 * D_alpha

            r1, r2 = rng.random(total_features), rng.random(total_features)
            A2 = 2 * a * r1 - a;  C2 = 2 * rng.random(total_features)
            D_beta  = np.abs(C2 * beta_pos  - positions[i])
            X2 = beta_pos  - A2 * D_beta

            r1, r2 = rng.random(total_features), rng.random(total_features)
            A3 = 2 * a * r1 - a;  C3 = 2 * rng.random(total_features)
            D_delta = np.abs(C3 * delta_pos - positions[i])
            X3 = delta_pos - A3 * D_delta

            positions[i] = np.clip((X1 + X2 + X3) / 3.0, -6, 6)

        n_selected = int(alpha_mask.sum())
        history_score.append(alpha_score)
        history_acc.append(alpha_acc)
        history_ndim.append(n_selected)

        print(f"Iter {iteration+1:3d}/{N_ITERATIONS} | "
              f"Alpha fitness={alpha_score:.4f} | "
              f"val_acc={alpha_acc*100:.2f}% | "
              f"features={n_selected}/{total_features} | a={a:.3f}")

    print(f"\n✅ GWO Done | Selected {alpha_mask.sum()} / {total_features} features")
    print(f"   Validation accuracy (Alpha): {alpha_acc*100:.2f}%")

    selected_idx = np.where(alpha_mask)[0]
    X_tr_full  = np.vstack([X_train, X_val])
    y_tr_full  = np.concatenate([y_train, y_val])

    Xt_full = torch.tensor(X_tr_full[:, selected_idx], dtype=torch.float32)
    Xt_test = torch.tensor(X_test[:, selected_idx],    dtype=torch.float32)
    yt_full = torch.tensor(y_tr_full, dtype=torch.long)
    yt_test = torch.tensor(y_test,    dtype=torch.long)

    final_loader = DataLoader(TensorDataset(Xt_full, yt_full), batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(TensorDataset(Xt_test, yt_test),  batch_size=BATCH_SIZE)

    final_model = MLP(len(selected_idx), num_classes, HIDDEN_DIM, NUM_LAYERS).to(device)
    criterion   = nn.CrossEntropyLoss()
    optimizer   = optim.Adam(final_model.parameters(), lr=LR)
    scheduler   = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * 2)

    print("\nFinal training on train+val with selected features...")
    for _ in range(EPOCHS * 2):
        final_model.train()
        for xb, yb in final_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(final_model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

    final_model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (final_model(xb).argmax(1) == yb).sum().item()
            total   += len(yb)

    test_acc = correct / total
    print(f"\n{'='*50}")
    print(f"TEST ACCURACY  : {test_acc*100:.2f}%")
    print(f"Features used  : {len(selected_idx)} / {total_features}  "
          f"({100*len(selected_idx)/total_features:.1f}% of original)")
    print(f"Reduction      : {total_features - len(selected_idx)} features removed")
    print(f"{'='*50}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history_score, marker='o', ms=3)
    axes[0].set_title("GWO Alpha Fitness")
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("Fitness (loss + penalty)")
    axes[1].plot([a*100 for a in history_acc], marker='o', ms=3, color='green')
    axes[1].set_title("GWO Val Accuracy (Alpha wolf)")
    axes[1].set_xlabel("Iteration"); axes[1].set_ylabel("Accuracy (%)")
    axes[2].plot(history_ndim, marker='o', ms=3, color='orange')
    axes[2].set_title("Features Selected (Alpha wolf)")
    axes[2].set_xlabel("Iteration"); axes[2].set_ylabel("# Features")
    axes[2].axhline(total_features, color='red', linestyle='--', label='Original dim')
    axes[2].legend()
    plt.suptitle(f"GWO Feature Selection | Final Test Acc: {test_acc*100:.2f}%", fontweight='bold')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")

    torch.save({
        "selected_indices": selected_idx,
        "model_state": final_model.state_dict(),
        "test_accuracy": test_acc,
        "num_features": len(selected_idx),
    }, save_path)
    print(f"Model + selected indices saved to {save_path}")

    return selected_idx, final_model, test_acc
