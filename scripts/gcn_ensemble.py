import src.utils.utils as utils
from src.models.gcn_classifier import GCNClassifier
from src.data_loader import load_data, load_rks
import src.coreset as coreset
from src.config import CONFIG
import math

import warnings
warnings.filterwarnings("ignore")

def main():

    DATASET = "cub200" # cub200 or cifar10
    CORESET_SELECTION_METHOD = "SCOSSB"  # ["random", "randomB", "SCOSS", "SCOSSB", "SCOSSCC", "moderate", "moderateB"]
    RATIO = 0.1

    cfg = CONFIG.get(DATASET)

    if cfg is None:
        raise ValueError(f"Dataset '{DATASET}' not supported.")
    
    rks_cc = load_rks(DATASET)

    train_features, test_features, train_labels, test_labels = load_data(DATASET)

    threshold = utils.compute_median_distances(train_features, train_labels)

    embeddings_list = []

    for _ in range(10):
        features, labels, train_index, test_index, _ = coreset.select_sample_method(CORESET_SELECTION_METHOD, train_features, test_features, train_labels, test_labels, threshold, math.ceil(len(train_features) * RATIO), rks_cc)

        rks = utils.run_ball_tree(features, k=cfg["number_neighbors"])

        clf = GCNClassifier(
            rks = rks,
            pN = len(labels),
            knn = 'knnr',
            number_neighbors = cfg["number_neighbors"],
            lr = cfg["lr"],
            epoch = cfg["epoch"]
            )

        clf.prepare(test_index, train_index, features, labels)

        embeddings, _ = clf.train_and_predict()
        embeddings_list.append(embeddings)

    final_embedding = utils.ensemble(embeddings_list)

    accuracy = utils.compute_accuracy(final_embedding, test_index, labels)

    print(
        f"Dataset: {DATASET}\n"
        f"Coreset Method: {CORESET_SELECTION_METHOD}\n"
        f"Ratio: {RATIO:.2%}\n"
        f"Coreset Size: {len(train_index)}\n"
        f"Accuracy: {accuracy:.4f}"
    )

if __name__ == "__main__":
    main()