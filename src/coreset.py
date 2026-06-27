import numpy as np
import src.utils.utils as utils
from src.data_loader import load_rks

SCOSSCC_PARAMETER = 0.9
PARTITIONS_NUMBER = 16

def Random(train, test, train_labels, test_labels, sample_length):

    idx = np.random.choice(len(train), size=sample_length, replace=False)

    final_filter = np.zeros(len(train), dtype=bool)
    final_filter[idx] = True

    return (*utils.select_features(final_filter, train, test, train_labels, test_labels), final_filter)

def RandomB(train, test, train_labels, test_labels, len_sample):
    train = np.array(train)
    train_labels = np.array(train_labels)

    classes = np.unique(train_labels)
    num_classes = len(classes)

    k_per_class = len_sample // num_classes

    final_filter = np.zeros(len(train_labels), dtype=bool)

    for classe in classes:
        class_idxs = np.where(train_labels == classe)[0]
        class_idxs = np.random.permutation(class_idxs)

        selected = class_idxs[:k_per_class]

        final_filter[selected] = True

    final_filter = select_missing_elements(final_filter, len_sample)

    return (*utils.select_features(final_filter, train, test, train_labels, test_labels), final_filter)

def SCOSS(train, test, train_labels, test_labels, threshold, sample_length):

    final_filter = np.zeros(len(train), dtype=bool)

    final_filter = select_missing_elements_balanced(final_filter, train_labels, len(np.unique(train_labels)))

    intervals = utils.create_intervals_per_group(threshold, len(train)//PARTITIONS_NUMBER)

    final_filter = simple_selection(threshold, intervals, sample_length, final_filter)

    final_filter = select_missing_elements(final_filter, sample_length)

    return (*utils.select_features(final_filter, train, test, train_labels, test_labels), final_filter)
  
def SCOSSB(train, test, train_labels, test_labels, threshold, len_sample):
    classes = np.unique(train_labels)
    num_classes = len(classes)


    len_class_sample = max(1, len_sample // num_classes)
    final_filter = np.zeros_like(threshold, dtype = bool)

    #for each class:
    for classe in classes:
        
        #select equivalent threshold
        class_threshold, class_idxs = utils.select_class_threshold(threshold, train_labels, classe)

        #calculate the number of intervalos
        num_intervals = min(len_class_sample, utils.select_number_of_intervals(threshold, class_threshold, PARTITIONS_NUMBER))
        
        elements_per_interval = len(class_threshold) // num_intervals

        #select intervals
        intervals = utils.create_intervals_per_group(class_threshold, elements_per_interval)
        
        #sample
        class_filter = simple_selection(class_threshold, intervals, len_class_sample, np.zeros(len(class_threshold), dtype=bool))

        #select missing values if exists (balanced - per class)
        class_filter = select_missing_elements(class_filter, len_class_sample)

        #mapping to final filter
        final_filter[class_idxs[class_filter]] = True

        if np.sum(final_filter) == len_sample:
            break
    

    # select missing elementos if exists
    final_filter = select_missing_elements(final_filter, len_sample)

    return (*utils.select_features(final_filter, train, test, train_labels, test_labels), final_filter)

def SCOSSCC(train, test, train_labels, test_labels, threshold, len_sample, labels_CC, percentage):

    len_sample_IS = int(len_sample * percentage)
    len_sample_CC = len_sample - len_sample_IS

# BALANCED INTERVAL SELECTION
########################################################################################
    classes = np.unique(train_labels)
    num_classes = len(classes)


    len_class_sample = max(1, len_sample_IS // num_classes)
    final_filter = np.zeros_like(threshold, dtype = bool)

    #for each class:
    for classe in classes:
        
        #select equivalent threshold
        class_threshold, class_idxs = utils.select_class_threshold(threshold, train_labels, classe)

        #calculate the number of intervalos
        num_intervals = min(len_class_sample, utils.select_number_of_intervals(threshold, class_threshold, PARTITIONS_NUMBER))
        #
        # print(num_intervals, end = ' |')
        elements_per_interval = len(class_threshold) // num_intervals

        #select intervals
        intervals = utils.create_intervals_per_group(class_threshold, elements_per_interval)
        
        #sample
        class_filter = simple_selection(class_threshold, intervals, len_class_sample, np.zeros(len(class_threshold), dtype=bool))

        #select missing values if exists (balanced - per class)
        class_filter = select_missing_elements(class_filter, len_class_sample)

        #mapping to final filter
        final_filter[class_idxs[class_filter]] = True

        if np.sum(final_filter) == len_sample_IS:
            break

# CONNECTED COMPONENTS
############################################################################################
    component_sizes = np.bincount(labels_CC)

    mask_remaining = ~final_filter

    components_remaining = {}

    for idx in np.where(mask_remaining)[0]:
        comp = labels_CC[idx]
        components_remaining.setdefault(comp, []).append(idx)
    
    cc_selected = []

    sorted_components = sorted(components_remaining.items(), key=lambda x: component_sizes[x[0]], reverse=True)

    remaining_comps = list(components_remaining.keys())
    remaining_sizes = [component_sizes[c] for c in remaining_comps]

    cc_size = np.percentile(remaining_sizes, 50) if remaining_sizes else 0


    #one per component garanteed (priorizing greater components)
    for comp, comp_nodes in sorted_components:
        if len(cc_selected) < len_sample_CC and len(comp_nodes) > 0 and component_sizes[comp] >= cc_size:
            chosen = np.random.choice(comp_nodes, 1, replace=False)
            cc_selected.extend(chosen)

    remaining = len_sample_CC - len(cc_selected)

    #choose extra elements if there are remaining
    if remaining > 0:
        already_selected = set(cc_selected)

        all_nodes = np.array([node for comp, nodes in sorted_components if component_sizes[comp] >= cc_size for node in nodes if node not in already_selected])
        remaining = min(remaining, len(all_nodes))

        extra = np.random.choice(all_nodes, remaining, replace = False)
        cc_selected.extend(extra)
    

    final_filter[cc_selected] = True
    final_filter = final_filter.astype(bool)

    # select missing elementos if exists (final fallback)
    final_filter = select_missing_elements(final_filter, len_sample)

    return (*utils.select_features(final_filter, train, test, train_labels, test_labels), final_filter)

def Moderate(train, test, train_labels, test_labels, threshold, sample_length):

    final_filter = moderate_selection(threshold, sample_length)

    return (*utils.select_features(final_filter, train, test, train_labels, test_labels), final_filter)

def ModerateB(train, test, train_labels, test_labels, threshold, sample_length):
    train = np.array(train)
    train_labels = np.array(train_labels)

    classes = np.unique(train_labels)
    num_classes = len(classes)

    k_per_class = sample_length // num_classes
    remainder  = sample_length % num_classes

    final_filter = np.zeros(len(train_labels), dtype=bool)

    for classe in classes:
        class_threshold, class_idxs = utils.select_class_threshold(threshold, train_labels, classe)

        extra = 1 if remainder > 0 else 0
        if remainder > 0:
            remainder -= 1

        k = k_per_class + extra

        k = min(k, len(class_threshold))

        if k > 0:
            class_filter = moderate_selection(class_threshold, k)
            final_filter[class_idxs[class_filter]] = True

    return (*utils.select_features(final_filter, train, test, train_labels, test_labels), final_filter)

def create_filter(threshold, intervalo):
    """
    threshold : array de valores
    intervalo : tupla (a, b)
    ultimo : bool -> se é o último intervalo
    """

    a, b = intervalo
    
    return (threshold >= a) & (threshold <= b)

def simple_selection(threshold, intervals, sample_length, final_filter):
    
    selected = np.sum(final_filter)
    remaining = sample_length - selected

    if remaining <= 0:
        return final_filter

    size = max(1, remaining // len(intervals))

    for interval in intervals:

        if remaining <= 0:
            break

        simple_filter = create_filter(threshold, interval)

        available = simple_filter & (~final_filter)

        idxs = np.where(available)[0]

        if len(idxs) == 0:
            continue

        current_size = min(size, remaining, len(idxs))

        selection = np.random.choice(idxs, size=current_size, replace=False)

        final_filter[selection] = True

        remaining -= current_size

    return final_filter

def moderate_selection(threshold, sample_length):

    threshold = np.array(threshold)

    sorted_idx = np.argsort(threshold)

    n = len(threshold)
    m = sample_length

    a = (n - m) // 2
    b = (n - m) - a

    selected_idx = sorted_idx[a:n - b]

    final_filter = np.zeros(n, dtype=bool)
    final_filter[selected_idx] = True

    return final_filter

def select_missing_elements_balanced(final_filter, train_labels, len_sample):
    missing = len_sample - np.sum(final_filter)

    if missing <= 0:
        return final_filter
    
    false_idx = np.where(~final_filter)[0]
    false_labels = train_labels[false_idx]

    classes, counts = np.unique(false_labels, return_counts=True)
    
    per_class = missing // len(classes)
    remainder = missing % len(classes)

    chosen_indices = []

    for i, cls in enumerate(classes):
        cls_idx = false_idx[false_labels == cls]

        n_select = per_class + (1 if i < remainder else 0)

        n_select = min(n_select, len(cls_idx))

        if n_select > 0:
            selected = np.random.choice(cls_idx, size=n_select, replace=False)
            chosen_indices.extend(selected)

    if len(chosen_indices) < missing:
        remaining_pool = np.setdiff1d(false_idx, chosen_indices)
        extra = np.random.choice(remaining_pool, size=missing - len(chosen_indices), replace=False)
        chosen_indices.extend(extra)

    final_filter[chosen_indices] = True

    return final_filter

def select_missing_elements(final_filter, len_sample):
    missing = len_sample - np.sum(final_filter)

    if missing <= 0:
        return final_filter
    
    false_idx = np.where(~final_filter)[0]

    chosen = np.random.choice(false_idx, size=missing, replace=False)

    final_filter[chosen] = True

    return final_filter

def select_sample_method(method, train, test, train_labels, test_labels, threshold, sample_length, rks_cc):

    if method == "random":
        return Random(train, test, train_labels, test_labels, sample_length)

    elif method == "randomB":
        return RandomB(train, test, train_labels, test_labels, sample_length)
    
    elif method == "SCOSS":
        return SCOSS(train, test, train_labels, test_labels, threshold, sample_length)
    
    elif method == "SCOSSB":
        return SCOSSB(train, test, train_labels, test_labels, threshold, sample_length)
    
    elif method == "SCOSSCC":

        n_comp , labels_CC = utils.compute_connected_components(rks_cc)

        return SCOSSCC(train, test, train_labels, test_labels, threshold, sample_length, labels_CC, SCOSSCC_PARAMETER)
    
    elif method == "moderate":
        return Moderate(train, test, train_labels, test_labels, threshold, sample_length)
    
    elif method == "moderateB":
        return ModerateB(train, test, train_labels, test_labels, threshold, sample_length)

    else:
        raise ValueError(f"Invalid method.")

