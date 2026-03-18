import torch
from torch.utils.data import Dataset, DataLoader


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features.float()
        self.labels = labels.long()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def get_feature_loader(features, labels, batch_size=64, shuffle=True):
    ds = FeatureDataset(features, labels)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
