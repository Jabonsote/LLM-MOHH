def crossover(parent_a, parent_b, random_seed):
    n = len(parent_a)
    left = random_seed % n
    right = left + 1 + (random_seed // max(1, n)) % max(1, n - left)
    right = min(n, right)
    child = list(parent_a)
    mapping = {}
    for index in range(left, right):
        mapping[int(parent_a[index])] = int(parent_b[index])
        child[index] = int(parent_b[index])
    present = set(child[left:right])
    for index in list(range(right, n)) + list(range(0, left)):
        value = int(child[index])
        while value in present:
            value = mapping[value]
        child[index] = value
    return child, list(parent_b)
