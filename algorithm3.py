import networkx as nx
import random

def genetic_algorithm(graph, k, population_size=50, generations=100):
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(graph):
        raise ValueError("k must be an integer from 1 to the number of nodes")
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Expected a simple undirected graph")
    if population_size < 2 or generations < 0:
        raise ValueError("Use population_size >= 2 and generations >= 0")
    # Generate an initial population of random partitions
    population = [random_partition(graph, k) for _ in range(population_size)]

    for generation in range(generations):
        # Evaluate the fitness of each partition in the population
        fitness_scores = [fitness(graph, partition) for partition in population]

        # Select the top-performing partitions for reproduction
        selected_indices = select_top_indices(fitness_scores, 0.2)
        selected_population = [population[i] for i in selected_indices]
        elite = max(population, key=lambda p: fitness(graph, p)).copy()

        # Reproduce to create a new population
        new_population = reproduce(selected_population, population_size)

        # Mutate the new population to introduce genetic diversity
        new_population = [mutate(partition) for partition in new_population]
        new_population[0] = elite

        # Replace the old population with the new one
        population = new_population

    # Return the best partition found in the final generation
    best_partition = max(population, key=lambda p: fitness(graph, p))
    return best_partition

def random_partition(graph, k):
    # Generate a random partition of the graph into k subsets
    vertices = list(graph.nodes())
    random.shuffle(vertices)
    partition = {v: i % k for i, v in enumerate(vertices)}
    return partition

def fitness(graph, partition):
    # Calculate the fitness of a partition (minimize cut size)
    cut_size = 0
    for edge in graph.edges():
        if partition[edge[0]] != partition[edge[1]]:
            cut_size += 1
    return -cut_size  # Negative cut size for maximization

def select_top_indices(scores, top_percentage):
    # Select the top-performing individuals based on fitness scores
    num_top = min(len(scores), max(2, int(top_percentage * len(scores))))
    return sorted(range(len(scores)), key=lambda i: scores[i])[-num_top:]

def reproduce(population, target_size):
    # Reproduce the population by crossover
    new_population = []

    while len(new_population) < target_size:
        parent1, parent2 = random.sample(population, 2)
        nodes = list(parent1)
        crossover_point = random.randint(1, len(nodes) - 1) if len(nodes) > 1 else 1
        child = {v: parent1[v] if i < crossover_point else parent2[v] for i, v in enumerate(nodes)}
        capacities = {label: list(parent1.values()).count(label) for label in set(parent1.values())}
        counts = {label: list(child.values()).count(label) for label in capacities}
        for vertex in nodes:
            if counts[child[vertex]] > capacities[child[vertex]]:
                destination = next(label for label in capacities if counts[label] < capacities[label])
                counts[child[vertex]] -= 1
                child[vertex] = destination
                counts[destination] += 1
        new_population.append(child)

    return new_population

def mutate(partition, mutation_rate=0.1):
    # Introduce random mutations to the partition
    mutated_partition = partition.copy()

    for vertex in mutated_partition:
        if random.random() < mutation_rate:
            other = random.choice(list(mutated_partition))
            mutated_partition[vertex], mutated_partition[other] = mutated_partition[other], mutated_partition[vertex]

    return mutated_partition

# Example usage
if __name__ == "__main__":
    random.seed(42)
    graph = nx.path_graph(10)
    result = genetic_algorithm(graph, 2)
    print("Final Partition:", result)
    print("Cut Size:", -fitness(graph, result))
