import base64
import pickle

import networkx as nx
import pytest
from rdkit.Chem.rdchem import BondType
import sys, os

from src.gflownet.algo.trajectory_balance import TrajectoryBalance
from src.gflownet.config import Config
from src.gflownet.envs.frag_mol_env import FragMolBuildingEnvContext
from src.gflownet.envs.graph_building_env import (
    ActionIndex,
    Graph,
    GraphAction,
    GraphActionType,
    GraphBuildingEnv,
    GraphBuildingEnvContext,
)
from src.gflownet.envs.mol_building_env import MolBuildingEnvContext
from src.gflownet.models import bengio2021flow

# This unit test suite tests various functionalities of the graph building environment, including state expansion and graph hashing.
def build_two_node_states(ctx: GraphBuildingEnvContext):
    '''
    Builds all possible two-node states for the given graph building environment context.

    Args:
        ctx (GraphBuildingEnvContext): The context for the graph building environment.

    Returns:
        dict[int, nx.Graph]: A dictionary mapping state indices to their corresponding two-node graphs.
    
    >>> Example:
        >>> two_node_states = build_two_node_states(ctx)
        >>> isinstance(two_node_states, dict)
        True
    '''
    # TODO: This is actually fairly generic code that will probably be reused by other tests in the future.
    # Having a proper class to handle graph-indexed hash maps would probably be good.
    graph_cache: dict[str, nx.Graph] = {}
    graph_by_idx = {}
    _graph_cache_buckets = {}

    # We're enumerating all states of length two, but we could've just as well randomly sampled
    # some states.
    env = GraphBuildingEnv()

    def g2h(g: nx.Graph) -> str:
        '''
        Computes a unique hash for the given graph `g` that accounts for node and edge attributes.
        This is used to identify isomorphic graphs and avoid redundant expansions.
        Args:
            g (nx.Graph): The graph to hash.

        Returns:
            str: A unique hash string for the graph.
        >>> Example:
            >>> g = nx.Graph()
            >>> g.add_node(0)
            >>> g.add_node(1)
            >>> g.add_edge(0, 1)
            >>> g2h(g)
            'some_hash_string'
        '''
        gc = g.to_directed()
        for e in gc.edges:
            gc.edges[e]["v"] = (
                str(gc.edges[e].get(f"{e[0]}_attach", -1)) + "_" + str(gc.edges[e].get(f"{e[1]}_attach", -1))
            )
        h = nx.algorithms.graph_hashing.weisfeiler_lehman_graph_hash(gc, "v", "v")
        if h not in _graph_cache_buckets:
            _graph_cache_buckets[h] = [g]
            return h + "_0"
        else:
            bucket = _graph_cache_buckets[h]
            for i, gp in enumerate(bucket):
                if nx.algorithms.isomorphism.is_isomorphic(g, gp, lambda a, b: a == b, lambda a, b: a == b):
                    return h + "_" + str(i)
            # Nothing was isomorphic
            bucket.append(g)
            return h + "_" + str(len(bucket) - 1)

    mdp_graph = nx.DiGraph()
    mdp_graph.add_node(0)
    graph_by_idx[0] = env.new()

    def expand(s: nx.Graph, idx: int)->None:
        '''
        Recursively expands all children of the given state `s` and update the MDP graph.

        Args:
            s: The current state to expand.
            idx: The index of the current state in the MDP graph.
        Returns:
            None: This function does not return anything.
        >>> Example:
            >>> s = nx.Graph()
            >>> s.add_node(0)
            >>> s.add_node(1)
            >>> s.add_edge(0, 1)
            >>> expand(s, 0)
            None
        '''
        # Recursively expand all children of s
        gd = ctx.graph_to_Data(s)
        action_masks = [getattr(gd, gat.mask_name) for gat in ctx.action_type_order]
        for at, mask in enumerate(action_masks):
            if at == 0:  # Ignore Stop action
                continue
            nz = mask.nonzero()
            for i in nz:  # Only expand non-masked legal actions
                aidx = ActionIndex(at, i[0].item(), i[1].item())
                ga = ctx.ActionIndex_to_GraphAction(gd, aidx)
                sp = env.step(s, ga)
                h = g2h(sp)
                if h in graph_cache:
                    idxp = graph_cache[h][1]
                else:
                    idxp = len(mdp_graph)
                    mdp_graph.add_node(idxp)
                    graph_cache[h] = (sp, idxp)
                    graph_by_idx[idxp] = sp
                    expand(sp, idxp)
                mdp_graph.add_edge(idx, idxp)

    expand(graph_by_idx[0], 0)
    return [graph_by_idx[i] for i in list(nx.topological_sort(mdp_graph))]


def get_frag_env_ctx() -> FragMolBuildingEnvContext:
    '''
    Gets the context for the fragment-based molecular building environment.

    Returns:
        FragMolBuildingEnvContext: The context for the fragment-based environment.
    >>> Example:
        >>> ctx = get_frag_env_ctx()
        >>> isinstance(ctx, FragMolBuildingEnvContext)
        True
    '''
    return FragMolBuildingEnvContext(max_frags=2, fragments=bengio2021flow.FRAGMENTS[:20])


def get_atom_env_ctx() -> MolBuildingEnvContext:
    '''
    Gets the context for the atom-based molecular building environment.

    Returns:
        MolBuildingEnvContext: The context for the atom-based environment.
    >>> Example:
        >>> ctx = get_atom_env_ctx()
        >>> isinstance(ctx, MolBuildingEnvContext)
        True
    '''
    return MolBuildingEnvContext(atoms=["C", "N"], expl_H_range=[0], charges=[0], max_nodes=2)


@pytest.fixture
def two_node_states_frags(request: pytest.FixtureRequest)-> list[nx.Graph]:
    '''
    Gets the two-node states for the fragment-based environment.

    Returns:
        list[nx.Graph]: A list of two-node states represented as NetworkX graphs.
    >>> Example:
        >>> states = two_node_states_frags(request)
        >>> all(isinstance(s, nx.Graph) for s in states)
        True
    '''
    data = request.config.cache.get("frag_env/two_node_states", None)
    if data is None:
        data = build_two_node_states(get_frag_env_ctx())
        # pytest caches through JSON so we have to make a clean enough string
        request.config.cache.set("frag_env/two_node_states", base64.b64encode(pickle.dumps(data)).decode())
    else:
        data = pickle.loads(base64.b64decode(data))
    return data


@pytest.fixture
def two_node_states_atoms(request: pytest.FixtureRequest) -> list[nx.Graph]:
    '''
    Get the two-node states for the atom-based environment.

    Returns:
        list[nx.Graph]: A list of two-node states represented as NetworkX graphs.
    >>> Example:
        >>> states = two_node_states_atoms(request)
        >>> all(isinstance(s, nx.Graph) for s in states)
        True
    '''
    data = request.config.cache.get("atom_env/two_node_states", None)
    if data is None:
        data = build_two_node_states(get_atom_env_ctx())
        # pytest caches through JSON so we have to make a clean enough string
        request.config.cache.set("atom_env/two_node_states", base64.b64encode(pickle.dumps(data)).decode())
    else:
        data = pickle.loads(base64.b64decode(data))
    return data


def _test_backwards_action_mask_equivalence(two_node_states: list[nx.Graph], ctx: GraphBuildingEnvContext) -> None:
    """This tests that FragMolBuildingEnvContext implements backwards action masks correctly. It treats
    GraphBuildingEnv.count_backward_transitions as the ground truth and raises an error if there is
    a different number of actions leading to the parents of any state.
    Args:
        two_node_states (list[nx.Graph]): A list of two-node states represented as NetworkX graphs.
        ctx (GraphBuildingEnvContext): The context for the environment.
    Raises:
        ValueError: If the number of backward transitions does not match the computed mask sum.
    >>> Example:
        >>> _test_backwards_action_mask_equivalence(two_node_states_frags(request), get_frag_env_ctx())
        ValueError: If the number of backward transitions does not match the computed mask sum.
    """
    env = GraphBuildingEnv()
    for i in range(1, len(two_node_states)):
        g = two_node_states[i]
        n = env.count_backward_transitions(g, check_idempotent=False)
        nm = 0
        gd = ctx.graph_to_Data(g)
        for u, k in enumerate(ctx.bck_action_type_order):
            m = getattr(gd, k.mask_name)
            nm += m.sum()
        if n != nm:
            raise ValueError()


def _test_backwards_action_mask_equivalence_ipa(two_node_states: list[nx.Graph], ctx: GraphBuildingEnvContext) -> None:
    """This tests that FragMolBuildingEnvContext implements backwards masks correctly. It treats
    GraphBuildingEnv.count_backward_transitions as the ground truth and raises an error if there is
    a different number of actions leading to the parents of any state.

    This test also accounts for idempotent actions.
    Args:
        two_node_states (list[nx.Graph]): A list of two-node states represented as NetworkX graphs.
        ctx (GraphBuildingEnvContext): The context for the environment.
    Raises:
        ValueError: If the number of backward transitions does not match the computed mask sum.
    >>> Example:
        >>> _test_backwards_action_mask_equivalence_ipa(two_node_states_frags(request), get_frag_env_ctx())
        ValueError: If the number of backward transitions does not match the computed mask sum.
    """
    env = GraphBuildingEnv()
    cfg = Config()
    cfg.algo.max_nodes = 2
    algo = TrajectoryBalance(env, ctx, cfg)
    for i in range(1, len(two_node_states)):
        g = two_node_states[i]
        n = env.count_backward_transitions(g, check_idempotent=True)
        gd = ctx.graph_to_Data(g)
        # To check that we're computing masks correctly, we need to check that there is the same
        # number of idempotent action classes, i.e. groups of actions that lead to the same parent.
        equivalence_classes: list[list[tuple[int, int, int]]] = []
        for u, k in enumerate(ctx.bck_action_type_order):
            m = getattr(gd, k.mask_name)
            for aidx in m.nonzero():
                aidx = ActionIndex(u, aidx[0].item(), aidx[1].item())
                for c in equivalence_classes:
                    # Here `a` could have been added in another equivalence class by
                    # get_idempotent_actions. If so, no need to check it.
                    if aidx in c:
                        break
                else:
                    ga = ctx.ActionIndex_to_GraphAction(gd, aidx, fwd=False)
                    gp = env.step(g, ga)
                    # TODO: It is a bit weird that get_idempotent_actions is in an algo class,
                    # probably also belongs in a graph utils file.
                    ipa = algo.get_idempotent_actions(g, gd, gp, ga)
                    equivalence_classes.append(ipa)
        if n != len(equivalence_classes):
            raise ValueError()


def test_backwards_action_mask_equivalence_frag(two_node_states_frags: list[nx.Graph]):
    '''
    Tests that the backward action mask equivalence holds for fragment-based two-node states.

    Args:
        two_node_states_frags (list[nx.Graph]): A list of two-node states represented as NetworkX graphs.
    >>> Example:
        >>> two_node_states_frags = get_two_node_states_frag()
        >>> test_backwards_action_mask_equivalence_frag(two_node_states_frags)
        True
    '''
    _test_backwards_action_mask_equivalence(two_node_states_frags, get_frag_env_ctx())


def test_backwards_action_mask_equivalence_ipa_frag(two_node_states_frags: list[nx.Graph]):
    '''
    Tests that the backward action mask equivalence holds for fragment-based two-node states using the IPA method.

    Args:
        two_node_states_frags (list[nx.Graph]): A list of two-node states represented as NetworkX graphs.
    >>> Example:
        >>> two_node_states_frags = get_two_node_states_frag()
        >>> test_backwards_action_mask_equivalence_ipa_frag(two_node_states_frags)
        True
    '''
    _test_backwards_action_mask_equivalence_ipa(two_node_states_frags, get_frag_env_ctx())


def test_backwards_action_mask_equivalence_atom(two_node_states_atoms: list[nx.Graph]):
    '''
    Tests that the backward action mask equivalence holds for atom-based two-node states.

    Args:
        two_node_states_atoms (list[nx.Graph]): A list of two-node states represented as NetworkX graphs.
    >>> Example:
        >>> two_node_states_atoms = get_two_node_states_atom()
        >>> test_backwards_action_mask_equivalence_atom(two_node_states_atoms)
        True
    '''
    _test_backwards_action_mask_equivalence(two_node_states_atoms, get_atom_env_ctx())


def test_backwards_action_mask_equivalence_ipa_atom(two_node_states_atoms: list[nx.Graph]):
    '''
    Tests that the backward action mask equivalence holds for atom-based two-node states using the IPA method.

    Args:
        two_node_states_atoms (list[nx.Graph]): A list of two-node states represented as NetworkX graphs.
    >>> Example:
        >>> two_node_states_atoms = get_two_node_states_atom()
        >>> test_backwards_action_mask_equivalence_ipa_atom(two_node_states_atoms)
        True
    '''
    _test_backwards_action_mask_equivalence_ipa(two_node_states_atoms, get_atom_env_ctx())


def test_atom_backwards_mask_disallows_removing_attributed_edges():
    '''
    Tests that the atom-based backward mask disallows removing attributed edges.
    >>> Example:
        >>> test_atom_backwards_mask_disallows_removing_attributed_edges()
        AssertError: Cannot remove attributed edge

    '''
    ctx = MolBuildingEnvContext(atoms=["C"], expl_H_range=[0], charges=[0], max_nodes=3)
    env = GraphBuildingEnv()
    g = Graph()
    for i in range(3):
        g.add_node(i, v="C")
    g.add_edge(0, 1)
    g.add_edge(1, 2, type=BondType.DOUBLE)
    g.add_edge(0, 2)

    gd = ctx.graph_to_Data(g)
    remove_edge_idx = ctx.GraphAction_to_ActionIndex(
        gd, GraphAction(GraphActionType.RemoveEdge, source=1, target=2)
    )
    remove_edge_attr_idx = ctx.GraphAction_to_ActionIndex(
        gd, GraphAction(GraphActionType.RemoveEdgeAttr, source=1, target=2, attr="type")
    )

    assert gd.remove_edge_mask[remove_edge_idx.row_idx, remove_edge_idx.col_idx].item() == 0
    assert gd.remove_edge_attr_mask[remove_edge_attr_idx.row_idx, remove_edge_attr_idx.col_idx].item() == 1
    assert env.count_backward_transitions(g, check_idempotent=False) == sum(
        getattr(gd, action_type.mask_name).sum().item() for action_type in ctx.bck_action_type_order
    )
