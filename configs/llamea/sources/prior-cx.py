def crossover(parent_a, parent_b, random_seed):
    position = {int(value): index for index, value in enumerate(parent_a)}
    visited = [False] * len(parent_a)
    child_a = [None] * len(parent_a)
    child_b = [None] * len(parent_b)
    cycle = 0
    for start in range(len(parent_a)):
        if visited[start]:
            continue
        indices = []
        cursor = start
        while not visited[cursor]:
            visited[cursor] = True
            indices.append(cursor)
            cursor = position[int(parent_b[cursor])]
        source_first, source_second = (
            (parent_a, parent_b) if cycle % 2 == 0 else (parent_b, parent_a)
        )
        for index in indices:
            child_a[index] = source_first[index]
            child_b[index] = source_second[index]
        cycle += 1
    return child_a, child_b
