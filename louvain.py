import numpy as np
# I used Gemini Neon in web browser to help me with fixing bugs and when errors occured.
# And also, code for testing - in test.ipynb is written by gemini neon - every line.

class Louvain:
    """
    Implementation of the Louvain algorithm (https://arxiv.org/pdf/0803.0476)
    """
    def __init__(self, random_seed=42):
        self.random_seed = random_seed

        self.assigned_communities = None  # 1d numpy array: community id for each node
        self.modularity = 0.0  # modularity score Q

    def compute_modularity(self, A, communities):
        """
        Compute modularity Q directly:
        Q = (1 / 2m) * sum_{i,j} [ A_ij - (k_i * k_j) / 2m ] * delta(c_i, c_j)
        """
        n = A.shape[0]
        m = A.sum() / 2
        if m == 0:
            return 0.0

        k = A.sum(axis=1)
        q = 0.0

        for i in range(n):
            for j in range(n):
                if communities[i] == communities[j]:  # c_i == c_j
                    q += A[i, j] - (k[i] * k[j]) / (2 * m)

        return q / (2 * m)

    def get_communities(self, A):
        """
        Run the Louvain algorithm on an undirected weighted adjacency matrix A.
        """
        rng = np.random.default_rng(self.random_seed)
        current_A = np.array(A, dtype=float)  # copy, because it gets smaller and smaller as we merge communities
        n_nodes = current_A.shape[0]

        communities = np.arange(n_nodes)  # initially: node 0 -> comm 0, node 1 -> comm 1, etc.

        while True:
            # phase 1: local modularity maximization
            new_communities, is_better = self.phase_one(current_A, rng)

            if not is_better:
                break

            # compress community ids to 0..K-1 so they match the indices of the next matrix
            _, new_communities = np.unique(new_communities, return_inverse=True)

            # project new community assignments back onto the original nodes
            # example:
            #   communities     = [0, 0, 1, 1, 2, 2] - 6 original nodes in 3 nodes
            #   new_communities = [0, 0, 1]          - nodes 0 and 1 merged into 0
            #   result          = [0, 0, 0, 0, 1, 1]
            communities = [new_communities[c] for c in communities]

            # stop if all nodes have merged into one single community
            if len(np.unique(new_communities)) == 1:
                break

            # phase 2: graph aggregation
            current_A = self.phase_two(current_A, new_communities)

        self.assigned_communities = np.array(communities)
        self.modularity = self.compute_modularity(A, self.assigned_communities)
        return self

    def phase_one(self, A, rng):
        """
        Phase 1: Local modularity maximization (direct version).
        Tries moving each node i to each neighbor's community and checks Q directly.
        """
        n = A.shape[0]
        communities = np.arange(n)  # node i -> community i
        current_q = self.compute_modularity(A, communities)

        nodes = np.arange(n)
        is_better = False

        while True:
            any_node_moved = False
            rng.shuffle(nodes)

            for i in nodes:
                c_i = communities[i]
                best_c = c_i
                best_q = current_q

                # find neighbors of node i (excluding self-loops)
                neighbors = []
                for j in range(n):
                    if j != i and A[i, j] > 0:
                        neighbors.append(j)

                # look at each neighbor j and try moving i into j's community
                for j in neighbors:
                    c_j = communities[j]

                    if c_j == c_i:
                        continue  # i and j are already in the same community

                    # try moving node i to community c_j and compute new modularity
                    communities[i] = c_j
                    new_q = self.compute_modularity(A, communities)

                    if new_q > best_q:
                        best_q = new_q
                        best_c = c_j

                # select the best choice for maximizing modularity
                communities[i] = best_c

                if best_c != c_i:
                    current_q = best_q
                    any_node_moved = True
                    is_better = True

            if not any_node_moved:
                break

        return communities, is_better

    def phase_two(self, A, communities):
        """
        Phase 2: rebuild the A matrix for merged communities. Each community becomes a single node in the new graph.
        """
        n = A.shape[0]
        n_comms = int(communities.max()) + 1
        new_A = np.zeros((n_comms, n_comms), dtype=float)

        # sum weights of all edges between communities (internal edges become self-loops on diagonal)
        for i in range(n):
            for j in range(n):
                c_i = communities[i]
                c_j = communities[j]
                new_A[c_i][c_j] += A[i][j]

        return new_A