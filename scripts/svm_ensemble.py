import src.utils.utils as utils
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from src.data_loader import load_data, load_rks
import src.coreset as coreset
from src.config import CONFIG
import math
import numpy as np
import scipy.special as sp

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

    scores_list = []
    classes_list = []

    for _ in range(10):
        features, labels, train_index, test_index, _ = coreset.select_sample_method(CORESET_SELECTION_METHOD, train_features, test_features, train_labels, test_labels, threshold, math.ceil(len(train_features) * RATIO), rks_cc)

        X_train = features[train_index]
        y_train = labels[train_index]

        X_test = features[test_index]
        y_test = labels[test_index]

        model = SVC(kernel='rbf', C=10)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        scores = model.decision_function(X_test)

        scores_list.append(scores)
        classes_list.append(model.classes_)

    global_classes = np.unique(y_train)
    scores_list = [sp.softmax(s, axis=1) for s in scores_list]

    y_pred = utils.ensemble_svm(scores_list, classes_list, global_classes)

    accuracy = accuracy_score(y_test, y_pred) * 100

    print(
        f"Dataset: {DATASET}\n"
        f"Coreset Method: {CORESET_SELECTION_METHOD}\n"
        f"Ratio: {RATIO:.2%}\n"
        f"Coreset Size: {len(train_index)}\n"
        f"Accuracy: {accuracy:.4f}"
    )

if __name__ == "__main__":
    main()