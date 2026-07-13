from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

CONFIG = {
    "cub200": {
        "data_dir": DATA_DIR / "CUB200",
        "features": "cub200_resnet152.npy",
        "classes": "cub200_classes.txt",
        "rks_cc": "cub200_rks_k5.txt",
        "number_neighbors": 40,
        "lr": 0.01,
        "epoch": 200,
    },

    "cifar10": {
        "data_dir": DATA_DIR / "CIFAR10",
        "features": "cifar10_resnet152.npy",
        "classes": "cifar10_classes.txt",
        "rks_cc": "cifar10_rks_k5.txt",
        "number_neighbors": 30,
        "lr": 0.001,
        "epoch": 300,
    },
}
