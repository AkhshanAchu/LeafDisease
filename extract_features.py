import torch
from tqdm import tqdm

from data.loader import download_dataset, get_full_dataset, get_full_loader
from models.tiny_cnn import TinyCNN, TinyCNNFeatureExtractor

CNN_WEIGHTS  = "tinycnn.pt"
SAVE_PATH    = "tinycnn_features.pt"
BATCH_SIZE   = 128


def main():
    download_dataset()

    dataset = get_full_dataset()
    loader  = get_full_loader(dataset, batch_size=BATCH_SIZE)

    device      = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = len(dataset.classes)

    backbone = TinyCNN(num_classes)
    backbone.load_state_dict(torch.load(CNN_WEIGHTS, map_location=device))
    backbone.to(device)

    extractor = TinyCNNFeatureExtractor(backbone)
    extractor.to(device)
    extractor.eval()

    all_features, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Extracting features"):
            images = images.to(device)
            feats  = extractor(images)
            all_features.append(feats.cpu())
            all_labels.append(labels)

    features = torch.cat(all_features)
    labels   = torch.cat(all_labels)

    print(f"Feature shape: {features.shape}")

    torch.save({"features": features, "labels": labels}, SAVE_PATH)
    print(f"Features saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()
