def crossover(parent_a, parent_b, random_seed):
    n = len(parent_a)
    left = random_seed % n
    right = left + 1 + (random_seed // max(1, n)) % max(1, n - left)
    right = min(n, right)
    child = [None] * n
    segment = set()
    for index in range(left, right):
        child[index] = int(parent_b[index])
        segment.add(int(parent_b[index]))
    mapping = {
        int(parent_b[index]): int(parent_a[index]) for index in range(left, right)
    }
    for index in list(range(right, n)) + list(range(0, left)):
        value = int(parent_a[index])
        while value in segment:
            value = mapping[value]
        child[index] = value
    return child, list(parent_b)
