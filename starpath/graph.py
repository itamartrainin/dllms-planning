"""Star-Path tasks: random star graphs and the path from the center to a target.

Star (`star_path`): a center vertex with `num_arms` arms, each a chain of
`arm_length - 1` further vertices. A sample is a flat list of vertex ids:

    [u_1, v_1, ..., u_E, v_E,  source, target,  p_1, ..., p_path_length]
     \---- shuffled edges ---/  \--- task ---/  \------- path --------/

Two-sided star (`two_sided_star`): `num_arms` parallel chains that all start
at the source and all end at the target, so the arm can no longer be read off
the target. The task adds one more token, a vertex in the middle of the
correct arm, to make the path unique:

    [edges..., source, target, intermediate, p_1, ..., p_path_length]

In both, the path starts at the source (the center) and follows the target's
arm for path_length vertices; with reverse=True it is written back to front.
Vertex ids are drawn without replacement from {0, ..., num_node_names - 1}.
"""

import random
from pathlib import Path

import torch
from tqdm import tqdm

GRAPH_TYPES = ("star_path", "two_sided_star")


def dataset_name(num_arms, arm_length, path_length, reverse, num_node_names):
    return f"ARMS_{num_arms}_ARMLEN_{arm_length}_PATHLEN_{path_length}_REV_{reverse}_N_{num_node_names}"


def sequence_dims(graph_type, num_arms, arm_length, path_length):
    """Returns (num_edges, prefix_length, seq_length)."""
    num_edges = num_arms * (arm_length - 1)
    task_tokens = 3 if graph_type == "two_sided_star" else 2
    prefix_length = 2 * num_edges + task_tokens
    return num_edges, prefix_length, prefix_length + path_length


def get_edges(sequence, num_edges):
    return [(sequence[i], sequence[i + 1]) for i in range(0, 2 * num_edges, 2)]


def to_string(sequence, num_edges, path_length):
    """Human-readable form: `(a,b), (c,d) :: s --> t [:: hint] :: p1, p2, ...`."""
    edges = ", ".join(f"({u},{v})" for u, v in get_edges(sequence, num_edges))
    task = sequence[2 * num_edges:len(sequence) - path_length]
    hint = f" :: via {task[2]}" if len(task) > 2 else ""
    path = ", ".join(str(x) for x in sequence[-path_length:])
    return f"{edges} :: {task[0]} --> {task[1]}{hint} :: {path}"


def _key(sequence):
    return ",".join(str(x) for x in sequence)


class _UniqueSampler:
    """Samples sequences that were never returned before and are not in `exclude`.

    Passing the test set as `exclude` makes online training data free of
    repetitions and of overlap with the test set.
    """

    def __init__(self, num_arms, arm_length, path_length, num_node_names, reverse=False, exclude=None):
        assert path_length <= arm_length, "Path length must be less than or equal to arm length."
        self.num_arms = num_arms
        self.arm_length = arm_length
        self.path_length = path_length
        self.num_node_names = num_node_names
        self.reverse = reverse
        self.num_edges = num_arms * (arm_length - 1)
        self.seen = set(_key(s) for s in (exclude if exclude is not None else []))

    def generate(self):
        raise NotImplementedError

    def generate_batch(self, batch_size, verbose=False):
        batch = {}
        attempts = 0
        with tqdm(total=batch_size, desc="Generating sequences", disable=not verbose) as pbar:
            while len(batch) < batch_size:
                attempts += 1
                if attempts > 10**6:
                    raise RuntimeError("Could not generate any more unique sequences (after 1M attempts).")

                sequence = self.generate()
                key = _key(sequence)
                if key not in self.seen:
                    batch[key] = sequence
                    self.seen.add(key)
                    pbar.update(1)

        return list(batch.values())


class StarPath(_UniqueSampler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_nodes = self.num_edges + 1

    def generate(self):
        nodes = list(range(self.num_node_names))
        random.shuffle(nodes)
        nodes = nodes[:self.num_nodes]

        source = nodes.pop()
        arm = nodes[:self.arm_length - 1]  # the first arm leads to the target
        target = arm[-1]
        path = [source] + arm[:self.path_length - 1]
        if self.reverse:
            path = path[::-1]

        arm_size = self.arm_length - 1
        edges = []
        for a in range(self.num_arms):
            for i in range(arm_size):
                if i == 0:
                    edges.append([source, nodes[a * arm_size]])
                else:
                    edges.append([nodes[a * arm_size + i - 1], nodes[a * arm_size + i]])
        random.shuffle(edges)

        return [x for edge in edges for x in edge] + [source, target] + path


class TwoSidedStar(_UniqueSampler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.arm_length >= 3, "Arm length must be at least 3 (source, intermediate, target)."
        self.num_nodes = 2 + self.num_arms * (self.arm_length - 2)

    def generate(self):
        nodes = list(range(self.num_node_names))
        random.shuffle(nodes)
        nodes = nodes[:self.num_nodes]

        source, target, inner = nodes[0], nodes[1], nodes[2:]
        arm_size = self.arm_length - 2

        edges = []
        for a in range(self.num_arms):
            arm_nodes = [source] + inner[a * arm_size:(a + 1) * arm_size] + [target]
            edges.extend([arm_nodes[i], arm_nodes[i + 1]] for i in range(len(arm_nodes) - 1))

        first_arm = inner[:arm_size]  # the path follows the first arm
        intermediate = first_arm[(arm_size - 1) // 2]
        path = [source] + (first_arm + [target])[:self.path_length - 1]
        if self.reverse:
            path = path[::-1]
        random.shuffle(edges)

        return [x for edge in edges for x in edge] + [source, target, intermediate] + path


def make_generator(graph_type, *args, **kwargs):
    assert graph_type in GRAPH_TYPES, f"Unknown graph type: {graph_type}"
    return (TwoSidedStar if graph_type == "two_sided_star" else StarPath)(*args, **kwargs)


def load_test_set(test_dir):
    """Loads `<test_dir>/test.data` (a list of sequences) as a LongTensor [N, seq_length]."""
    sequences = torch.load(Path(test_dir) / "test.data")
    return torch.tensor(sequences, dtype=torch.long)
