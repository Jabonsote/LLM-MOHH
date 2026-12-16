def crossover(parent_a, parent_b, random_seed):
    n = len(parent_a)
    a = [int(value) for value in parent_a]
    b = [int(value) for value in parent_b]
    state = (int(random_seed) ^ 2654435769) & 4294967295

    def below(limit):
        nonlocal state
        state = (state * 1664525 + 1013904223) & 4294967295
        return (state >> 8) % limit if limit > 1 else 0

    order = list(range(n))
    for index in range(n - 1, 0, -1):
        swap = below(index + 1)
        order[index], order[swap] = order[swap], order[index]
    take = below(n + 1)
    chosen = set(order[:take])
    position_in_a = [0] * n
    position_in_b = [0] * n
    for index, value in enumerate(a):
        position_in_a[value] = index
    for index, value in enumerate(b):
        position_in_b[value] = index
    child_a = [None] * n
    child_b = [None] * n
    for value in chosen:
        child_a[position_in_a[value]] = value
        child_b[position_in_b[value]] = value
    used_a = set(value for value in child_a if value is not None)
    used_b = set(value for value in child_b if value is not None)
    free_a = [value for value in b if value not in used_a]
    free_b = [value for value in a if value not in used_b]
    index_a = index_b = 0
    for position in range(n):
        if child_a[position] is None:
            child_a[position] = free_a[index_a]
            index_a += 1
        if child_b[position] is None:
            child_b[position] = free_b[index_b]
            index_b += 1
    return child_a, child_b
