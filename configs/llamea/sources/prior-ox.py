def crossover(parent_a, parent_b, random_seed):
    n = len(parent_a)
    start = random_seed % n
    end = min(n, start + 1 + random_seed % max(1, n - 1))
    child = [None] * n
    child[start:end] = list(parent_a[start:end])
    used = set(child[start:end])
    fill = [value for value in parent_b if value not in used]
    positions = list(range(end, n)) + list(range(0, start))
    for position, value in zip(positions, fill):
        child[position] = value
    return child, child[::-1]
