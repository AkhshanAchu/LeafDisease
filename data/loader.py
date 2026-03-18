import kagglehub
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

DATASET_PATH = None


def download_dataset():
    global DATASET_PATH
    DATASET_PATH = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
    print("Path to dataset files:", DATASET_PATH)
    return DATASET_PATH


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])


def get_full_dataset(root=None):
    if root is None:
        root = f"{DATASET_PATH}/plantvillage dataset/segmented"
    return datasets.ImageFolder(root=root, transform=get_transform())


def get_loaders(dataset, batch_size=32, train_split=0.8, num_workers=2):
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers)

    return train_loader, val_loader


def get_full_loader(dataset, batch_size=128, num_workers=2):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
