# 1. IMPORT

import math
from collections import Counter, defaultdict

# 2. DATASET

inputs = [
    ({'level':'Senior','lang':'Java','tweets':'no','phd':'no'}, False),
    ({'level':'Senior','lang':'Java','tweets':'no','phd':'yes'}, False),
    ({'level':'Mid','lang':'Python','tweets':'no','phd':'no'}, True),
    ({'level':'Junior','lang':'Python','tweets':'no','phd':'no'}, True),
    ({'level':'Junior','lang':'R','tweets':'yes','phd':'no'}, True),
    ({'level':'Junior','lang':'R','tweets':'yes','phd':'yes'}, False),
    ({'level':'Mid','lang':'R','tweets':'yes','phd':'yes'}, True),
    ({'level':'Senior','lang':'Python','tweets':'no','phd':'no'}, False),
    ({'level':'Senior','lang':'R','tweets':'yes','phd':'no'}, True),
    ({'level':'Junior','lang':'Python','tweets':'yes','phd':'no'}, True),
    ({'level':'Senior','lang':'Python','tweets':'yes','phd':'yes'}, True),
    ({'level':'Mid','lang':'Python','tweets':'no','phd':'yes'}, True),
    ({'level':'Mid','lang':'Java','tweets':'yes','phd':'no'}, True),
    ({'level':'Junior','lang':'Python','tweets':'no','phd':'yes'}, False)
]

# 3. ENTROPY

def entropy(class_probabilities):
    return sum(-p * math.log(p, 2) for p in class_probabilities if p)


def class_probabilities(labels):
    total = len(labels)
    return [count / total for count in Counter(labels).values()]


def data_entropy(labeled_data):
    labels = [label for _, label in labeled_data]
    probabilities = class_probabilities(labels)
    return entropy(probabilities)

# 4. PARTITION

def partition_by(inputs, attribute):
    groups = defaultdict(list)
    for input in inputs:
        key = input[0][attribute]
        groups[key].append(input)
    return groups


def partition_entropy(subsets):
    total = sum(len(subset) for subset in subsets)
    return sum(data_entropy(subset) * len(subset) / total for subset in subsets)


def partition_entropy_by(inputs, attribute):
    partitions = partition_by(inputs, attribute)
    return partition_entropy(partitions.values())

# 5. BUILD TREE (ID3)

def build_tree_id3(inputs, split_candidates=None):

    if split_candidates is None:
        split_candidates = list(inputs[0][0].keys())

    num_inputs = len(inputs)
    num_trues = sum(1 for _, label in inputs if label)
    num_falses = num_inputs - num_trues

    # Nếu toàn True hoặc toàn False
    if num_trues == 0:
        return False
    if num_falses == 0:
        return True

    # Nếu hết thuộc tính
    if not split_candidates:
        return num_trues >= num_falses

    # Chọn thuộc tính tốt nhất
    best_attribute = min(
        split_candidates,
        key=lambda attr: partition_entropy_by(inputs, attr)
    )

    partitions = partition_by(inputs, best_attribute)
    new_candidates = [a for a in split_candidates if a != best_attribute]

    # Xây subtree
    subtrees = {
        attribute_value: build_tree_id3(subset, new_candidates)
        for attribute_value, subset in partitions.items()
    }

    # Trường hợp thiếu dữ liệu
    subtrees[None] = num_trues >= num_falses

    return (best_attribute, subtrees)

# 6. CLASSIFY

def classify(tree, input):

    if tree in [True, False]:
        return tree

    attribute, subtree_dict = tree
    subtree_key = input.get(attribute)

    if subtree_key not in subtree_dict:
        subtree_key = None

    subtree = subtree_dict[subtree_key]
    return classify(subtree, input)


# 7. MAIN

if __name__ == "__main__":

    tree = build_tree_id3(inputs)

    # Test 1
    test1 = {
        'level': 'Junior',
        'lang': 'Java',
        'tweets': 'yes',
        'phd': 'no'
    }

    # Test 2
    test2 = {
        'level': 'Junior',
        'lang': 'Java',
        'tweets': 'yes',
        'phd': 'yes'
    }

    print("Test 1:", classify(tree, test1))
    print("Test 2:", classify(tree, test2))