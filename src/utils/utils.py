import numpy as np
import torch
from sklearn.neighbors import BallTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

def select_features(filtro, treino, teste, treino_labels, teste_labels):
    treino_filtrado = treino[filtro]
    features = np.concatenate([treino_filtrado, teste])

    labels_treino_filtrado = np.array(treino_labels)[filtro]
    labels = np.concatenate([labels_treino_filtrado, teste_labels])

    #indexes
    train_index = np.arange(len(treino_filtrado))
    test_index = np.arange(len(treino_filtrado), len(features))

    return features, labels, train_index, test_index

def ensemble(embeddings_list):
    embeddings_tensor = [e if isinstance(e, torch.Tensor) else torch.from_numpy(e) for e in embeddings_list]

    final = torch.stack(embeddings_tensor).mean(dim=0)
    return final
    
def align_scores(scores, model_classes, global_classes):

    if scores.ndim == 1:
        scores = scores[:, np.newaxis]

    n_samples = scores.shape[0]
    aligned = np.zeros((n_samples, len(global_classes)))

    class_to_idx = {int(c): i for i, c in enumerate(global_classes)}

    if scores.shape[1] == 1 and len(model_classes) == 2:
        pos_class = int(model_classes[1])
        neg_class = int(model_classes[0])

        if pos_class in class_to_idx:
            aligned[:, class_to_idx[pos_class]] = scores[:, 0]

        if neg_class in class_to_idx:
            aligned[:, class_to_idx[neg_class]] = -scores[:, 0]

        return aligned

    for i, cls in enumerate(model_classes):
        cls = int(cls)

        if cls not in class_to_idx:
            continue

        aligned[:, class_to_idx[cls]] = scores[:, i]

    return aligned

def ensemble_svm(scores_list, classes_list, global_classes):
    aligned_scores = []

    for scores, cls in zip(scores_list, classes_list):
        aligned = align_scores(scores, cls, global_classes)
        aligned_scores.append(aligned)

    aligned_scores = np.array(aligned_scores)

    final_scores = np.mean(aligned_scores, axis=0)

    y_pred = global_classes[final_scores.argmax(axis=1)]
    return y_pred
    
def compute_acc(pred, test_index, labels):
    test_labels = [labels[i] for i in test_index]

    correct = sum(p == t for p, t in zip(pred, test_labels))
    return 100 * correct / len(pred)

def compute_accuracy(final_logits, test_index, labels):
    pred = torch.argmax(final_logits, dim=1)
    pred = pred[test_index].tolist()

    return compute_acc(pred, test_index, labels)

def num_classes(labels, train_index):
    return len(np.unique(labels[train_index]))

def select_class_threshold(threshold, train_labels, classe):
    threshold = np.array(threshold)
    train_labels = np.array(train_labels)

    class_filter = (train_labels == classe)
    class_threshold = threshold[class_filter]
    class_idxs = np.where(class_filter)[0]

    return class_threshold, class_idxs

def select_number_of_intervals(threshold, class_threshold, class_parameter): 
    amplitude_all = max(threshold) - min(threshold)
    amplitude_class = max(class_threshold) - min(class_threshold)

    return max(1, int(round((class_parameter * amplitude_class) / amplitude_all)))

def run_ball_tree(features, k=100):
    """
    Constrói uma estrutura BallTree a partir das features e retorna os rankings dos vizinhos mais próximos.

    Args:
        features (numpy.ndarray): Array de características (features) usado para construir a árvore.
                                  Formato esperado: (n_samples, n_features).
        k (int, opcional): Número de vizinhos mais próximos a serem retornados para cada amostra. Default: 100.

    Returns:
        - rks (numpy.ndarray): Índices dos k vizinhos mais próximos para cada ponto no array de entrada.
    """
    # Verifica se as features são válidas
    if not isinstance(features, np.ndarray):
        raise ValueError("As 'features' devem ser um array do tipo numpy.ndarray.")
    if features.ndim != 2:
        raise ValueError("As 'features' devem ser um array 2D no formato (n_samples, n_features).")

    # Cria a estrutura BallTree
    tree = BallTree(features)

    # Realiza a consulta para encontrar os k vizinhos mais próximos
    _, rks = tree.query(features, k=k)

    return rks

def knn_to_csr_fast(indices):
    n, k = indices.shape
    
    neighbors = indices[:, 1:]  # remove self
    
    row = np.repeat(np.arange(n), k-1)
    col = neighbors.flatten()
    
    data = np.ones(len(row))
    
    return csr_matrix((data, (row, col)), shape=(n, n))

def compute_connected_components(rks):
    A = knn_to_csr_fast(rks)
    A = A.maximum(A.T)          # create a digraph (directed graph)

    n_comp, labels = connected_components(A, directed=False)

    return n_comp, labels

def get_mean(features, targets):

    features = np.array(features)
    targets = np.array(targets)

    classes = np.unique(targets)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    prot = np.zeros((len(classes), features.shape[1]))

    for c in classes:
        class_data = features[targets == c]
        prot[class_to_idx[c]] = np.mean(class_data, axis=0)

    return prot, classes

def compute_median_distances(train, train_labels):

    train = np.array(train)
    train_labels = np.array(train_labels)

    prots, classes = get_mean(train, train_labels)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    distances = np.zeros(len(train))

    for c in classes:
        idxs = np.where(train_labels == c)[0]
        i = class_to_idx[c]

        diff = train[idxs] - prots[i]
        distances[idxs] = np.linalg.norm(diff, axis=1)

    return np.array(distances)

def create_intervals_per_group(threshold, k):
    t = np.sort(threshold)
    n = len(t)

    intervalos = []
    i = 0

    while i < n:
        j = min(i + k - 1, n - 1)

        while j + 1 < n and t[j + 1] == t[j]:
            j += 1

        inicio = t[i]
        fim = t[j]

        intervalos.append([inicio, fim])
        i = j + 1

    if len(intervalos) > 1:
        a, b = intervalos[-1]
        tamanho_ultimo = np.sum((t >= a) & (t <= b))

        if tamanho_ultimo < k:
            intervalos[-2][1] = b
            intervalos.pop()

    return [tuple(i) for i in intervalos]
