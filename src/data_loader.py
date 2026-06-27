import numpy as np
from src.config import CONFIG

def load_data(dataset_name):

    cfg = CONFIG.get(dataset_name)

    if cfg is None:
        raise ValueError(f"Dataset '{dataset_name}' not supported.")

    features = np.load(cfg["data_dir"] / cfg["features"], allow_pickle=True)

    classes = []
    with open(cfg["data_dir"] / cfg["classes"], encoding="utf-8") as f:
        classes = [line.strip() for line in f]

    if dataset_name == 'cub200':

        train_mask = [c.split('-')[1] == 'train' for c in classes]
        test_mask = [not x for x in train_mask]

        train = np.array([x for x, m in zip(features, train_mask) if m])
        test = np.array([x for x, m in zip(features, test_mask) if m])

        train_labels = np.array([int(x.split(':')[1]) for x, m in zip(classes, train_mask) if m])
        test_labels = np.array([int(x.split(':')[1]) for x, m in zip(classes, test_mask) if m])
    
    elif dataset_name == "cifar10":

        clss = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

        train_mask = [c.split('_')[0] == 'train' for c in classes]
        test_mask = [not x for x in train_mask]

        train = np.array([x for x, m in zip(features, train_mask) if m])
        test = np.array([x for x, m in zip(features, test_mask) if m])

        train_labels = np.array([clss.index(x.split(':')[1]) for x, m in zip(classes, train_mask) if m])
        test_labels = np.array([clss.index(x.split(':')[1]) for x, m in zip(classes, test_mask) if m])

    return train, test, train_labels, test_labels
    

def load_rks(dataset_name):
    cfg = CONFIG.get(dataset_name)

    if cfg is None:
        raise ValueError(f"Dataset '{dataset_name}' not supported.")

    rks_cc = np.loadtxt(cfg["data_dir"] / cfg["rks_cc"], dtype=int)

    return rks_cc
