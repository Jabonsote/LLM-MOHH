def crossover(parent_a, parent_b, random_seed):
    n = len(parent_a)
    a = [int(value) for value in parent_a]
    b = [int(value) for value in parent_b]
    state = (int(random_seed) ^ 2654435769) & 4294967295

    def randbelow(limit):
        nonlocal state
        state = (state * 1664525 + 1013904223) & 4294967295
        return (state >> 8) % limit if limit > 1 else 0

    mask = [randbelow(2) == 1 for _ in range(n)]
    if all(mask) or not any(mask):
        mask[randbelow(n)] = True
    kept_a = set(a[i] for i in range(n) if mask[i])
    kept_b = set(b[i] for i in range(n) if mask[i])
    child_a = a[:]
    child_b = b[:]
    fill_a = [value for value in b if value not in kept_a]
    fill_b = [value for value in a if value not in kept_b]
    index_a = index_b = 0
    for position in range(n):
        if not mask[position]:
            child_a[position] = fill_a[index_a]
            index_a += 1
            child_b[position] = fill_b[index_b]
            index_b += 1
    return child_a, child_b
