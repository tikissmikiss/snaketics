from __future__ import annotations

from dataclasses import dataclass, field
import random
import copy


@dataclass(frozen=True)
class NT:
    symbol: str


@dataclass(frozen=True)
class T:
    value: str


Symbol = NT | T
Production = tuple[Symbol, ...]
Grammar = dict[str, list[Production]]


def build_grammar(
    input_size: int,
    output_size: int,
    n_block_size: int = 1,
    n_minimum_size: int = 64,
) -> Grammar:
    if input_size < 1 or output_size < 1:
        raise ValueError("input_size and output_size must be >= 1")
    if n_block_size < 1:
        raise ValueError("n_block_size must be >= 1")
    if n_minimum_size < 1:
        raise ValueError("n_minimum_size must be >= 1")

    s_nt = NT("S")
    a_nt = NT("A")
    h_nt = NT("H")
    z_nt = NT("Z")
    n_nt = NT("N")

    slash = T("/")
    n_t = T("n")

    # n^I -> sequence of 'n' of length input_size
    prod_a: Production = tuple(n_t for _ in range(input_size))
    # n^O -> sequence of 'n' of length output_size
    prod_z: Production = tuple(n_t for _ in range(output_size))

    n_block: tuple[T, ...] = tuple(n_t for _ in range(n_block_size))
    n_minimum: tuple[T, ...] = tuple(n_t for _ in range(n_minimum_size))

    return {
        "S": [(a_nt, h_nt, slash, z_nt)],
        "A": [prod_a],
        "Z": [prod_z],
        "H": [
            (h_nt, slash, n_nt),
            (slash, n_nt),
        ],
        "N": [
            (*n_block, n_nt),
            (*n_minimum,),
        ],
    }


@dataclass
class DerivationNode:
    symbol: Symbol
    children: list["DerivationNode"] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def to_string(self) -> str:
        if isinstance(self.symbol, T):
            return self.symbol.value
        return "".join(child.to_string() for child in self.children)

    def to_layers(self) -> list[int]:
        """Returns [I, h_1, ..., h_k, O] from the generated string."""
        generated = self.to_string()
        parts = generated.split("/")
        return [chunk.count("n") for chunk in parts]

    def hidden_layers(self) -> list[int]:
        """Returns only the hidden layer sizes [h_1, ..., h_k]."""
        layers = self.to_layers()
        return layers[1:-1] if len(layers) > 2 else []

    def num_hidden_layers(self) -> int:
        """Returns the number of hidden layers."""
        return len(self.hidden_layers())

    def num_total_layers(self) -> int:
        """Returns total number of layers (input + hidden + output)."""
        return len(self.to_layers())

    def depth(self) -> int:
        """Returns the maximum depth (number of edges from root to deepest leaf)."""
        if self.is_leaf():
            return 0
        return 1 + max(child.depth() for child in self.children)


def generate_tree(
    grammar: Grammar,
    symbol: NT | T = NT("S"),
    max_depth: int = 6,
    rng: random.Random | None = None,
) -> DerivationNode:
    """Generates a derivation tree starting from `symbol` respecting `max_depth`."""
    if rng is None:
        rng = random.Random()

    if isinstance(symbol, T):
        return DerivationNode(symbol=symbol)

    productions: list[Production] = grammar[symbol.symbol]

    # When max_depth <= 1, filter out productions that introduce the same NT recursively
    if max_depth <= 1:
        non_recursive = [prod for prod in productions if symbol not in prod]
        candidates = non_recursive if non_recursive else productions
    else:
        candidates = productions

    chosen_prod = rng.choice(candidates)
    children = [
        generate_tree(
            grammar=grammar,
            symbol=child_sym,
            max_depth=max_depth - 1,
            rng=rng,
        )
        for child_sym in chosen_prod
    ]
    return DerivationNode(symbol=symbol, children=children)


def shared_nt_symbols(
    tree_a: DerivationNode,
    tree_b: DerivationNode,
    allowed_symbols: set[str] | None = None,
) -> list[str]:
    """Returns sorted/unique NT symbol names present in both trees."""
    nodes_a = collect_nt_nodes(tree_a, allowed_symbols)
    nodes_b = collect_nt_nodes(tree_b, allowed_symbols)

    symbols_a = {n.symbol.symbol for n in nodes_a if isinstance(n.symbol, NT)}
    symbols_b = {n.symbol.symbol for n in nodes_b if isinstance(n.symbol, NT)}
    return sorted(symbols_a & symbols_b)


def collect_nt_nodes(
    node: DerivationNode,
    allowed_symbols: set[str] | None = None,
) -> list[DerivationNode]:
    """Collects all non-terminal DerivationNodes matching allowed_symbols."""
    matches: list[DerivationNode] = []
    if isinstance(node.symbol, NT):
        if allowed_symbols is None or node.symbol.symbol in allowed_symbols:
            matches.append(node)

    for child in node.children:
        matches.extend(collect_nt_nodes(child, allowed_symbols))

    return matches


def replace_subtree(
    root: DerivationNode,
    target: DerivationNode,
    replacement: DerivationNode,
) -> bool:
    """Replaces `target` (by identity) with a deep copy of `replacement` inside `root`."""
    for idx, child in enumerate(root.children):
        if child is target:
            root.children[idx] = copy.deepcopy(replacement)
            return True
        if replace_subtree(child, target, replacement):
            return True
    return False
