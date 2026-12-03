"""Model topology discovery, unified layer filtering, and tensor-dataflow DAG tracing."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils.hooks import RemovableHandle

# Functional activation ops tracked during dynamic dataflow tracing.
_ACTIVATION_OPS: frozenset[Any] = frozenset(
    {
        F.relu,
        F.relu_,
        F.leaky_relu,
        F.leaky_relu_,
        F.elu,
        F.elu_,
        F.selu,
        F.selu_,
        F.prelu,
        F.gelu,
        F.silu,
        F.mish,
        F.hardswish,
        F.hardsigmoid,
        F.softmax,
        F.log_softmax,
        torch.relu,
        torch.relu_,
        torch.sigmoid,
        torch.tanh,
    }
)


def _iter_tensors(obj: Any) -> Iterable[torch.Tensor]:
    """Yield every ``torch.Tensor`` nested inside tuples, lists, or dicts."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_tensors(item)


def _is_inplace_op(func: Any, kwargs: dict[str, Any]) -> bool:
    """Return True if ``func`` mutates its first tensor argument in-place."""
    if kwargs.get("inplace") is True:
        return True
    name = getattr(func, "__name__", "")
    return isinstance(name, str) and name.endswith("_") and not name.endswith("__")


def _infer_layer_type(module: nn.Module) -> str:
    """Return a normalized coarse layer type string without coupling to legacy enums."""
    if isinstance(module, (nn.Linear, nn.Bilinear, nn.LazyLinear)):
        return "linear"
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return "conv"
    if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        return "conv_transpose"
    if isinstance(module, nn.Embedding):
        return "embedding"
    if isinstance(module, (nn.RNNBase, nn.RNN, nn.LSTM, nn.GRU)):
        return "rnn"
    if isinstance(module, nn.MultiheadAttention):
        return "attention"
    if isinstance(
        module,
        (
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.InstanceNorm1d,
            nn.InstanceNorm2d,
            nn.InstanceNorm3d,
            nn.LayerNorm,
            nn.GroupNorm,
        ),
    ):
        return "norm"
    if type(module).__name__ == "Conv1D" and isinstance(getattr(module, "nf", None), int):
        return "linear"
    return type(module).__name__.lower()


def extract_layer_metrics(module: nn.Module) -> dict[str, Any]:
    """Extract unified structural & I/O metrics for any PyTorch module.

    Consolidates ``extract_layer_io_metrics`` and ``infer_layer_info`` into a
    single source of truth.
    """
    metrics: dict[str, Any] = {
        "in_units": None,
        "out_units": None,
        "unit_type": "unknown",
        "layer_type": _infer_layer_type(module),
        "param_ids": {id(p) for p in module.parameters(recurse=False) if p.requires_grad},
    }

    if isinstance(module, nn.LazyLinear):
        in_f = getattr(module, "in_features", None)
        metrics.update(
            {
                "in_units": in_f if isinstance(in_f, int) and in_f > 0 else None,
                "out_units": int(module.out_features),
                "unit_type": "neurons",
            }
        )
    elif isinstance(module, nn.Linear):
        metrics.update(
            {
                "in_units": int(module.in_features),
                "out_units": int(module.out_features),
                "unit_type": "neurons",
            }
        )
    elif isinstance(module, nn.Bilinear):
        metrics.update(
            {
                "in_units": int(module.in1_features),
                "out_units": int(module.out_features),
                "unit_type": "neurons",
            }
        )
    elif isinstance(
        module,
        (
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
            nn.ConvTranspose1d,
            nn.ConvTranspose2d,
            nn.ConvTranspose3d,
        ),
    ):
        metrics.update(
            {
                "in_units": int(module.in_channels),
                "out_units": int(module.out_channels),
                "unit_type": "feature_maps",
            }
        )
    elif isinstance(module, nn.Embedding):
        metrics.update(
            {
                "in_units": int(module.num_embeddings),
                "out_units": int(module.embedding_dim),
                "unit_type": "embeddings",
            }
        )
    elif isinstance(module, (nn.RNNBase, nn.RNN, nn.LSTM, nn.GRU)):
        metrics.update(
            {
                "in_units": int(module.input_size),
                "out_units": int(module.hidden_size),
                "unit_type": "hidden_states",
            }
        )
    elif isinstance(module, nn.MultiheadAttention):
        metrics.update(
            {
                "in_units": int(module.embed_dim),
                "out_units": int(module.embed_dim),
                "unit_type": "attention_dim",
            }
        )
    elif isinstance(
        module,
        (
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.InstanceNorm1d,
            nn.InstanceNorm2d,
            nn.InstanceNorm3d,
        ),
    ):
        num_f = getattr(module, "num_features", None)
        metrics.update(
            {
                "in_units": int(num_f) if num_f is not None else None,
                "out_units": int(num_f) if num_f is not None else None,
                "unit_type": "normalized_channels",
            }
        )
    elif isinstance(module, nn.GroupNorm):
        metrics.update(
            {
                "in_units": int(module.num_channels),
                "out_units": int(module.num_channels),
                "unit_type": "normalized_channels",
            }
        )
    elif isinstance(module, nn.LayerNorm):
        ns = module.normalized_shape
        shape: int | None = int(ns[0]) if isinstance(ns, (tuple, list)) and ns else (int(ns) if isinstance(ns, int) else None)
        metrics.update(
            {
                "in_units": shape,
                "out_units": shape,
                "unit_type": "normalized_features",
            }
        )
    elif type(module).__name__ == "Conv1D" and isinstance((nf := getattr(module, "nf", None)), int):
        w = getattr(module, "weight", None)
        in_u = int(w.shape[0]) if isinstance(w, torch.Tensor) and w.ndim >= 2 else None
        metrics.update({"in_units": in_u, "out_units": nf, "unit_type": "neurons"})
    else:
        w = getattr(module, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim >= 1:
            metrics["out_units"] = int(w.shape[0])

    return metrics


@dataclass
class LayerFilter:
    """Unified predicate for selecting which modules belong in a probe topology."""

    target_layers: set[str] | None = None
    observable_types: tuple[type[nn.Module], ...] | None = None
    exclude_patterns: tuple[str, ...] = ()
    learnable_only: bool = True
    leaf_only: bool = True
    predicate: Callable[[nn.Module, str], bool] | None = None

    def matches(self, module: nn.Module, name: str) -> bool:
        """Return True if ``(module, name)`` should be probed."""
        if not name:
            return False
        if self.exclude_patterns and any(pat in name for pat in self.exclude_patterns):
            return False
        if self.predicate is not None:
            return bool(self.predicate(module, name))
        if self.target_layers is not None:
            return name in self.target_layers
        if self.leaf_only and any(True for _ in module.children()):
            return False
        if self.learnable_only and not any(True for _ in module.parameters(recurse=False)):
            return False
        if self.observable_types is not None:
            return isinstance(module, self.observable_types)
        return True


@dataclass
class ProbeNode:
    """Metadata for a single probed module in a :class:`ProbeGraph`."""

    name: str
    class_name: str
    module_ref: nn.Module
    layer_type: str
    param_ids: set[int] = field(default_factory=set)
    in_units: int | None = None
    out_units: int | None = None
    unit_type: str = "unknown"
    activation_fn: Callable[..., Any] | None = None
    depth: int | None = None
    has_inplace_consumer: bool = False

    _STRUCTURAL_FIELDS = ("class_name", "layer_type", "in_units", "out_units", "unit_type", "param_ids")

    def update_from(self, other: ProbeNode) -> bool:
        """Merge structural & dynamic discovery fields in-place; return True if changed."""
        changed = False
        if self.module_ref is not other.module_ref:
            self.module_ref = other.module_ref
            changed = True
        for attr in self._STRUCTURAL_FIELDS:
            old_val = getattr(self, attr)
            new_val = getattr(other, attr)
            if old_val != new_val and new_val is not None:
                setattr(self, attr, new_val)
                changed = True
        if other.activation_fn is not None and other.activation_fn != self.activation_fn:
            self.activation_fn = other.activation_fn
            changed = True
        if other.depth is not None and other.depth != self.depth:
            self.depth = other.depth
            changed = True
        if other.has_inplace_consumer and not self.has_inplace_consumer:
            self.has_inplace_consumer = True
            changed = True
        return changed

    def to_dict(self) -> dict[str, Any]:
        """Serialize node metadata to plain Python primitives."""
        act_name = (
            str(getattr(self.activation_fn, "__name__", type(self.activation_fn).__name__))
            if self.activation_fn is not None
            else None
        )
        return {
            "id": self.name,
            "class_name": self.class_name,
            "module_ref": str(self.module_ref),
            "layer_type": self.layer_type,
            "activation_fn": act_name,
            "in_units": self.in_units,
            "out_units": self.out_units,
            "unit_type": self.unit_type,
            "param_ids": sorted(self.param_ids),
            "depth": self.depth,
            "has_inplace_consumer": self.has_inplace_consumer,
        }


@dataclass(frozen=True)
class ProbeEdge:
    """Directed dataflow edge between two :class:`ProbeNode`s."""

    source: str
    target: str

    @property
    def name(self) -> str:
        return f"{self.source}->{self.target}"

    def to_dict(self) -> dict[str, str]:
        return {"source": self.source, "target": self.target}


class ProbeGraph:
    """Directed computation graph of probed layers."""

    def __init__(self) -> None:
        self.nodes: dict[str, ProbeNode] = {}
        self.edges: set[ProbeEdge] = set()

    def clear(self) -> None:
        self.nodes.clear()
        self.edges.clear()

    def add_node(self, node: ProbeNode) -> bool:
        existing = self.nodes.get(node.name)
        if existing is None:
            self.nodes[node.name] = node
            return True
        return existing.update_from(node)

    def add_edge(self, source: str, target: str) -> bool:
        if source == target or source not in self.nodes or target not in self.nodes:
            return False
        edge = ProbeEdge(source, target)
        if edge in self.edges:
            return False
        self.edges.add(edge)
        return True

    def prune_except(self, valid_names: set[str]) -> bool:
        """Remove stale nodes and incident edges not in ``valid_names``."""
        stale = [name for name in self.nodes if name not in valid_names]
        if not stale:
            return False
        for name in stale:
            del self.nodes[name]
        self.edges = {e for e in self.edges if e.source in self.nodes and e.target in self.nodes}
        return True

    def nodes_for_module(self, module: nn.Module) -> list[ProbeNode]:
        """Return all nodes referencing ``module`` (supports shared/tied modules)."""
        return [n for n in self.nodes.values() if n.module_ref is module]

    def compute_topological_depths(self) -> None:
        """Assign longest-path topological depths from DAG edges (0-indexed).

        Falls back to insertion order for disconnected nodes.
        """
        if not self.nodes:
            return
        if not self.edges:
            for idx, node in enumerate(self.nodes.values()):
                node.depth = idx
            return

        indegree: dict[str, int] = {name: 0 for name in self.nodes}
        children: dict[str, list[str]] = {name: [] for name in self.nodes}
        for edge in self.edges:
            children[edge.source].append(edge.target)
            indegree[edge.target] += 1

        queue: deque[str] = deque(name for name, deg in indegree.items() if deg == 0)
        depths: dict[str, int] = {name: 0 for name in queue}

        while queue:
            curr = queue.popleft()
            curr_depth = depths[curr]
            for nxt in children[curr]:
                cand = curr_depth + 1
                if cand > depths.get(nxt, 0):
                    depths[nxt] = cand
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        # Assign depths; any cycle remnants fall back to max_depth + 1
        max_d = max(depths.values(), default=0)
        for name, node in self.nodes.items():
            node.depth = depths.get(name, max_d + 1)


class GraphFormatter:
    """Stateless serializers for :class:`ProbeGraph`."""

    @classmethod
    def to_dict(cls, graph: ProbeGraph) -> dict[str, Any]:
        return {
            "nodes": cls.nodes_dict(graph),
            "edges": cls.edges_list(graph),
        }

    @classmethod
    def to_cytoscape(cls, graph: ProbeGraph) -> dict[str, list[dict[str, Any]]]:
        elements = [cls.node_to_cytoscape(n) for n in graph.nodes.values()]
        elements += [cls.edge_to_cytoscape(e) for e in sorted(graph.edges, key=lambda e: (e.source, e.target))]
        return {"elements": elements}

    @classmethod
    def node_to_cytoscape(cls, node: ProbeNode) -> dict[str, Any]:
        data = node.to_dict()
        label_keys = ("id", "class_name", "unit_type", "in_units", "out_units", "activation_fn")
        label_parts = [f"{k}: {data[k]}" for k in label_keys if data.get(k) not in (None, "")]
        data["label"] = "\n".join(label_parts)
        classes = f"node-{data.get('class_name', 'none').lower()} node-module"
        return {"data": data, "classes": classes}

    @classmethod
    def edge_to_cytoscape(cls, edge: ProbeEdge) -> dict[str, Any]:
        return {"data": edge.to_dict()}

    @classmethod
    def nodes_dict(cls, graph: ProbeGraph) -> dict[str, dict[str, Any]]:
        return {name: node.to_dict() for name, node in graph.nodes.items()}

    @classmethod
    def nodes_list(cls, graph: ProbeGraph) -> list[dict[str, Any]]:
        return [node.to_dict() for node in graph.nodes.values()]

    @classmethod
    def edges_list(cls, graph: ProbeGraph) -> list[dict[str, str]]:
        return [edge.to_dict() for edge in sorted(graph.edges, key=lambda e: (e.source, e.target))]

    @classmethod
    def edges_dict(cls, graph: ProbeGraph) -> dict[str, dict[str, str]]:
        return {
            edge.name: edge.to_dict()
            for edge in sorted(graph.edges, key=lambda e: (e.source, e.target))
        }


class _DataflowInterceptor(TorchFunctionMode):
    """Propagates producer-node lineage across tensor ops and detects activations & in-place ops."""

    def __init__(self, topology: ModelTopology) -> None:
        super().__init__()
        self._topology = topology

    def __torch_function__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        kw = kwargs or {}
        input_producers: set[str] = set()
        direct_producers: set[str] = set()

        for t in _iter_tensors(args):
            tid = id(t)
            prods = self._topology._tensor_lineage.get(tid)
            if prods:
                input_producers.update(prods)
            direct = self._topology._direct_output_owner.get(tid)
            if direct:
                direct_producers.update(direct)

        for t in _iter_tensors(kw):
            tid = id(t)
            prods = self._topology._tensor_lineage.get(tid)
            if prods:
                input_producers.update(prods)
            direct = self._topology._direct_output_owner.get(tid)
            if direct:
                direct_producers.update(direct)

        # Record in-place mutations on immediate layer outputs (critical for safe zero-copy async taps)
        if direct_producers and _is_inplace_op(func, kw):
            for node_name in direct_producers:
                node = self._topology.graph.nodes.get(node_name)
                if node is not None and not node.has_inplace_consumer:
                    node.has_inplace_consumer = True
                    self._topology._graph_changed_in_pass = True

        output = func(*args, **kw)

        # Record functional activation directly attributed via tensor lineage
        if func in _ACTIVATION_OPS and direct_producers:
            for node_name in direct_producers:
                node = self._topology.graph.nodes.get(node_name)
                if node is not None and node.activation_fn is None:
                    node.activation_fn = func
                    self._topology._graph_changed_in_pass = True

        # Propagate producer lineage to all output tensors (for residual skips, concats, pools, etc.)
        if input_producers:
            for out_t in _iter_tensors(output):
                tid = id(out_t)
                existing = self._topology._tensor_lineage.get(tid)
                if existing is None:
                    self._topology._tensor_lineage[tid] = set(input_producers)
                else:
                    existing.update(input_producers)
                # Keep tensor alive for the duration of this single traced pass so id() isn't recycled
                self._topology._pass_tensor_refs.append(out_t)

        return output


class ModelTopology:
    """Discovers a model's static structure and true dynamic dataflow DAG without mutating it."""

    def __init__(
        self,
        model: nn.Module,
        layer_filter: LayerFilter | None = None,
        on_graph_changed: Callable[[ProbeGraph], None] | None = None,
    ) -> None:
        self.model = model
        self.layer_filter = layer_filter or LayerFilter()
        self.on_graph_changed = on_graph_changed
        self.graph = ProbeGraph()
        self.has_dynamic_trace: bool = False

        # Ephemeral per-trace state (cleared on trace exit)
        self._tensor_lineage: dict[int, set[str]] = {}
        self._direct_output_owner: dict[int, set[str]] = {}
        self._pass_tensor_refs: list[torch.Tensor] = []
        self._graph_changed_in_pass = False

    def _build_node(self, name: str, module: nn.Module) -> ProbeNode:
        metrics = extract_layer_metrics(module)
        return ProbeNode(
            name=name,
            class_name=type(module).__name__,
            module_ref=module,
            layer_type=metrics["layer_type"],
            param_ids=metrics["param_ids"],
            in_units=metrics["in_units"],
            out_units=metrics["out_units"],
            unit_type=metrics["unit_type"],
        )

    def scan_static(self, model: nn.Module | None = None) -> ProbeGraph:
        """Scan ``model.named_modules()`` and reconcile ``self.graph`` (pruning removed layers)."""
        if model is not None and model is not self.model:
            self.model = model
            self.graph.clear()
            self.has_dynamic_trace = False

        changed = False
        valid_names: set[str] = set()
        for name, module in self.model.named_modules():
            if self.layer_filter.matches(module, name):
                valid_names.add(name)
                if self.graph.add_node(self._build_node(name, module)):
                    changed = True

        if self.graph.prune_except(valid_names):
            changed = True

        self.graph.compute_topological_depths()
        if changed and self.on_graph_changed is not None:
            self.on_graph_changed(self.graph)
        return self.graph

    def trace_context(self) -> _TraceContext:
        """Context manager that traces one forward pass to build the dataflow DAG."""
        return _TraceContext(self)

    def map(
        self,
        model: nn.Module | None = None,
        sample_input: Any = None,
    ) -> ProbeGraph:
        """Run static scan, and if ``sample_input`` is provided, trace one eval forward pass."""
        self.scan_static(model)
        if sample_input is None:
            return self.graph

        was_training = self.model.training
        first_param = next(self.model.parameters(), None)
        model_device = (
            getattr(self.model, "device", None)
            or (first_param.device if first_param is not None else torch.device("cpu"))
        )
        try:
            self.model.eval()
            with torch.no_grad(), self.trace_context():
                if isinstance(sample_input, torch.Tensor):
                    _ = self.model(sample_input.to(device=model_device))
                elif isinstance(sample_input, tuple):
                    moved = tuple(
                        x.to(device=model_device) if isinstance(x, torch.Tensor) else x
                        for x in sample_input
                    )
                    _ = self.model(*moved)
                elif isinstance(sample_input, dict):
                    moved_kw = {
                        k: v.to(device=model_device) if isinstance(v, torch.Tensor) else v
                        for k, v in sample_input.items()
                    }
                    _ = self.model(**moved_kw)
                else:
                    _ = self.model(sample_input)
        finally:
            self.model.train(was_training)

        return self.graph


class _TraceContext:
    """Active tracing context for :meth:`ModelTopology.trace_context`."""

    def __init__(self, topology: ModelTopology) -> None:
        self._topology = topology
        self._handles: list[RemovableHandle] = []
        self._interceptor = _DataflowInterceptor(topology)

    def __enter__(self) -> _TraceContext:
        topo = self._topology
        if not topo.graph.nodes:
            topo.scan_static()
        topo._tensor_lineage.clear()
        topo._direct_output_owner.clear()
        topo._pass_tensor_refs.clear()
        topo._graph_changed_in_pass = False

        # Group nodes by module_ref so shared modules fire cleanly without double-wiring
        for node in topo.graph.nodes.values():
            mod = node.module_ref
            node_name = node.name

            def _make_pre_hook(name: str):
                def _pre(_m: nn.Module, inputs: tuple[Any, ...]) -> None:
                    for t in _iter_tensors(inputs):
                        producers = topo._tensor_lineage.get(id(t))
                        if producers:
                            for src in producers:
                                if topo.graph.add_edge(src, name):
                                    topo._graph_changed_in_pass = True

                return _pre

            def _make_post_hook(name: str):
                def _post(_m: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                    for t in _iter_tensors(output):
                        tid = id(t)
                        topo._tensor_lineage[tid] = {name}
                        topo._direct_output_owner[tid] = {name}
                        topo._pass_tensor_refs.append(t)

                return _post

            self._handles.append(mod.register_forward_pre_hook(_make_pre_hook(node_name)))
            self._handles.append(mod.register_forward_hook(_make_post_hook(node_name)))

        self._interceptor.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._interceptor.__exit__(exc_type, exc_val, exc_tb)
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

        topo = self._topology
        topo._tensor_lineage.clear()
        topo._direct_output_owner.clear()
        topo._pass_tensor_refs.clear()
        if exc_type is None:
            topo.has_dynamic_trace = True
        topo.graph.compute_topological_depths()

        if topo._graph_changed_in_pass and topo.on_graph_changed is not None:
            topo.on_graph_changed(topo.graph)
