"""Camera topology graph: nodes, edges, adjacency queries, and distance calculations.

UNUSED:
- CameraGraph.get_edges_for_camera (lines 136-141): Convenience bidirectional edge lookup helper retained as a public graph API.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from src.core.multi_camera_types import (
    CameraEdgeConfig,
    CameraNodeConfig,
    EdgeDirection,
    EdgeType,
)

logger = logging.getLogger(__name__)

TOPOLOGY_FORMAT = "argus.topology"
TOPOLOGY_SCHEMA_VERSION = 2

DEFAULT_AUTO_LINK_RULES: Dict[str, Any] = {
    "enabled": True,
    "match_zone": True,
    "match_floor": True,
    "max_distance_px": 360.0,
    "default_edge_type": "adjacent",
    "default_transit_s": 5.0,
    "connect_unlinked": True,
}


class CameraGraph:
    """
    Represents the surveillance camera network as a directed graph.

    Nodes are cameras. Edges represent physical/operational relationships
    (overlap, adjacent, travel) with optional transition timing constraints.

    Provides topology queries (neighbors at radius N, shortest path distance)
    used by the search manager to determine which cameras to activate.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, CameraNodeConfig] = {}
        # Adjacency list: camera_id -> set of neighbor camera_ids
        # Stores the effective directed edges after resolving bidirectional edges.
        self._adj: Dict[str, Set[str]] = defaultdict(set)
        # Edge configs keyed by (source_id, target_id)
        self._edges: Dict[Tuple[str, str], CameraEdgeConfig] = {}
        # Optional background map image path
        self.background_map: Optional[str] = None

    # --- Node operations ---

    def add_node(self, config: CameraNodeConfig) -> None:
        """Add or update a camera node."""
        self._nodes[config.camera_id] = config
        if config.camera_id not in self._adj:
            self._adj[config.camera_id] = set()

    def remove_node(self, camera_id: str) -> None:
        """Remove a camera node and all its edges."""
        if camera_id not in self._nodes:
            return

        # Remove all edges involving this camera
        edges_to_remove = [
            key for key in self._edges
            if camera_id in key
        ]
        for key in edges_to_remove:
            self._remove_directed_edge(key[0], key[1])

        # Remove from adjacency list
        self._adj.pop(camera_id, None)
        for neighbors in self._adj.values():
            neighbors.discard(camera_id)

        del self._nodes[camera_id]

    def get_node(self, camera_id: str) -> Optional[CameraNodeConfig]:
        return self._nodes.get(camera_id)

    def all_camera_ids(self) -> List[str]:
        return list(self._nodes.keys())

    def node_count(self) -> int:
        return len(self._nodes)

    # --- Edge operations ---

    def add_edge(self, config: CameraEdgeConfig) -> None:
        """
        Add a connection between two cameras.

        Resolves EdgeDirection into the appropriate directed edges in the adjacency list.
        """
        src = config.source_camera_id
        tgt = config.target_camera_id

        if src not in self._nodes:
            raise ValueError(f"Source camera '{src}' not in graph")
        if tgt not in self._nodes:
            raise ValueError(f"Target camera '{tgt}' not in graph")
        if src == tgt:
            raise ValueError(f"Cannot create self-edge for camera '{src}'")

        # Store the canonical edge config
        self._edges[(src, tgt)] = config

        # Build directed adjacency based on direction
        if config.direction == EdgeDirection.BIDIRECTIONAL:
            self._adj[src].add(tgt)
            self._adj[tgt].add(src)
        elif config.direction == EdgeDirection.A_TO_B:
            self._adj[src].add(tgt)
            self._adj[tgt].discard(src)
        elif config.direction == EdgeDirection.B_TO_A:
            self._adj[tgt].add(src)
            self._adj[src].discard(tgt)

    def remove_edge(self, source_id: str, target_id: str) -> None:
        """Remove the edge between two cameras (both directions if bidirectional)."""
        self._remove_directed_edge(source_id, target_id)

    def _remove_directed_edge(self, source_id: str, target_id: str) -> None:
        config = self._edges.pop((source_id, target_id), None)
        # Also check reversed key for bidirectional edges stored with swapped IDs
        if config is None:
            config = self._edges.pop((target_id, source_id), None)

        if config is not None:
            self._adj.get(source_id, set()).discard(target_id)
            self._adj.get(target_id, set()).discard(source_id)

    def get_edge(self, source_id: str, target_id: str) -> Optional[CameraEdgeConfig]:
        """Get edge config between two cameras (checks both directions)."""
        edge = self._edges.get((source_id, target_id))
        if edge is None:
            edge = self._edges.get((target_id, source_id))
        return edge

    def get_edges_for_camera(self, camera_id: str) -> List[CameraEdgeConfig]:
        """Get all edge configs involving a specific camera."""
        return [
            config for key, config in self._edges.items()
            if camera_id in key
        ]

    def edge_count(self) -> int:
        return len(self._edges)

    # --- Topology queries ---

    def get_neighbors(self, camera_id: str, radius: int = 1) -> List[str]:
        """
        Get all camera IDs reachable within `radius` hops from `camera_id`.

        Uses BFS. Returns cameras at exactly radius=1..radius, excluding the source.
        Only traverses enabled edges and enabled cameras.
        """
        if camera_id not in self._nodes:
            return []

        visited: Set[str] = {camera_id}
        result: List[str] = []
        frontier: List[str] = [camera_id]

        for _ in range(radius):
            next_frontier: List[str] = []
            for node_id in frontier:
                for neighbor_id in self._adj.get(node_id, set()):
                    if neighbor_id in visited:
                        continue
                    # Check that the neighbor camera is enabled
                    neighbor_node = self._nodes.get(neighbor_id)
                    if neighbor_node is None or not neighbor_node.enabled:
                        continue
                    # Check that the edge is enabled
                    edge = self.get_edge(node_id, neighbor_id)
                    if edge is not None and not edge.enabled:
                        continue
                    visited.add(neighbor_id)
                    result.append(neighbor_id)
                    next_frontier.append(neighbor_id)
            frontier = next_frontier

        return result

    def get_neighbors_by_radius(
        self, camera_id: str, max_radius: int
    ) -> Dict[int, List[str]]:
        """
        Get neighbors grouped by hop distance from camera_id.

        Returns: {1: [cam_b, cam_c], 2: [cam_d, cam_e], ...}
        """
        if camera_id not in self._nodes:
            return {}

        visited: Set[str] = {camera_id}
        result: Dict[int, List[str]] = {}
        frontier: List[str] = [camera_id]

        for r in range(1, max_radius + 1):
            next_frontier: List[str] = []
            level_cameras: List[str] = []
            for node_id in frontier:
                for neighbor_id in self._adj.get(node_id, set()):
                    if neighbor_id in visited:
                        continue
                    neighbor_node = self._nodes.get(neighbor_id)
                    if neighbor_node is None or not neighbor_node.enabled:
                        continue
                    edge = self.get_edge(node_id, neighbor_id)
                    if edge is not None and not edge.enabled:
                        continue
                    visited.add(neighbor_id)
                    level_cameras.append(neighbor_id)
                    next_frontier.append(neighbor_id)
            if level_cameras:
                result[r] = level_cameras
            frontier = next_frontier

        return result

    def shortest_path_distance(self, source_id: str, target_id: str) -> int:
        """
        Compute shortest hop distance between two cameras via BFS.

        Returns -1 if no path exists.
        """
        if source_id not in self._nodes or target_id not in self._nodes:
            return -1
        if source_id == target_id:
            return 0

        visited: Set[str] = {source_id}
        queue: deque[Tuple[str, int]] = deque([(source_id, 0)])

        while queue:
            node_id, dist = queue.popleft()
            for neighbor_id in self._adj.get(node_id, set()):
                if neighbor_id == target_id:
                    return dist + 1
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    queue.append((neighbor_id, dist + 1))

        return -1

    def shortest_path_min_time(self, source_id: str, target_id: str) -> float:
        """
        Compute the minimum physical transit time between two cameras using Dijkstra's algorithm.
        Returns -1.0 if no path exists.
        """
        if source_id not in self._nodes or target_id not in self._nodes:
            return -1.0
        if source_id == target_id:
            return 0.0

        # Dijkstra priority queue: (cumulative_time, node_id)
        pq: List[Tuple[float, str]] = [(0.0, source_id)]
        min_times: Dict[str, float] = {source_id: 0.0}

        while pq:
            current_time, node_id = heapq.heappop(pq)

            if current_time > min_times.get(node_id, float('inf')):
                continue

            if node_id == target_id:
                return current_time

            for neighbor_id in self._adj.get(node_id, set()):
                edge = self.get_edge(node_id, neighbor_id)
                if not edge or not edge.enabled:
                    continue
                neighbor_node = self._nodes.get(neighbor_id)
                if not neighbor_node or not neighbor_node.enabled:
                    continue

                transit_s = edge.expected_min_transition_s or 0.0
                new_time = current_time + transit_s

                if new_time < min_times.get(neighbor_id, float('inf')):
                    min_times[neighbor_id] = new_time
                    heapq.heappush(pq, (new_time, neighbor_id))

        return -1.0

    # --- Validation ---

    def validate(self) -> List[str]:
        """
        Validate the graph configuration.

        Returns a list of error messages. Empty list means valid.
        """
        errors: List[str] = []

        # Check for unique camera IDs (enforced by dict, but check names)
        names = [n.name for n in self._nodes.values()]
        seen_names: Set[str] = set()
        for name in names:
            if name in seen_names:
                errors.append(f"Duplicate camera name: '{name}'")
            seen_names.add(name)

        # Check that all edge endpoints reference existing cameras
        for (src, tgt), config in self._edges.items():
            if src not in self._nodes:
                errors.append(f"Edge references non-existent camera: '{src}'")
            if tgt not in self._nodes:
                errors.append(f"Edge references non-existent camera: '{tgt}'")
            if src == tgt:
                errors.append(f"Self-edge on camera: '{src}'")

            # Validate transition times are sane
            if config.expected_min_transition_s is not None and config.expected_min_transition_s < 0:
                errors.append(f"Negative min transition time on edge {src}->{tgt}")
            if (config.expected_min_transition_s is not None
                    and config.expected_typical_transition_s is not None
                    and config.expected_min_transition_s > config.expected_typical_transition_s):
                errors.append(
                    f"Min transition > typical transition on edge {src}->{tgt}"
                )
            if (config.expected_typical_transition_s is not None
                    and config.expected_max_transition_s is not None
                    and config.expected_typical_transition_s > config.expected_max_transition_s):
                errors.append(
                    f"Typical transition > max transition on edge {src}->{tgt}"
                )

        # Validate camera IDs do not contain path traversal characters
        for cam in self._nodes.values():
            cid = cam.camera_id
            if (
                not isinstance(cid, str)
                or not cid
                or cid in (".", "..")
                or ".." in cid
                or any(ch in cid for ch in ("/", "\\", ":", "\x00"))
            ):
                errors.append(f"Invalid camera_id '{cid}': path separators or traversal sequences are not allowed")

        # Check that enabled cameras have valid sources
        for cam in self._nodes.values():
            if cam.enabled and cam.source is None:
                errors.append(f"Enabled camera '{cam.camera_id}' has no source")

        # Check that at least one camera exists when edges exist
        if self._edges and not self._nodes:
            errors.append("Edges exist but no cameras defined")

        return errors

    # --- Auto-Linking & Standardized Exchange Format ---

    def _normalize_auto_link_rules(self, rules: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        merged = dict(DEFAULT_AUTO_LINK_RULES)
        if isinstance(rules, dict):
            for key in DEFAULT_AUTO_LINK_RULES:
                if key in rules and rules[key] is not None:
                    merged[key] = rules[key]
        try:
            merged["max_distance_px"] = max(0.0, float(merged["max_distance_px"]))
        except (ValueError, TypeError):
            merged["max_distance_px"] = float(DEFAULT_AUTO_LINK_RULES["max_distance_px"])
        try:
            merged["default_transit_s"] = max(0.1, float(merged["default_transit_s"]))
        except (ValueError, TypeError):
            merged["default_transit_s"] = float(DEFAULT_AUTO_LINK_RULES["default_transit_s"])
        return merged

    def _ensure_layout_positions(self) -> None:
        """Assign clean grid coordinates if imported cameras lack positioned coordinates."""
        nodes = list(self._nodes.values())
        if len(nodes) <= 1:
            return
        unique_positions = {(round(n.position_x, 1), round(n.position_y, 1)) for n in nodes}
        if len(unique_positions) > 1:
            return
        cols = 3 if len(nodes) >= 3 else len(nodes)
        for idx, node in enumerate(nodes):
            col = idx % cols
            row = idx // cols
            node.position_x = 180.0 + col * 260.0
            node.position_y = 140.0 + row * 190.0

    def auto_link_cameras(self, rules: Optional[Dict[str, Any]] = None) -> int:
        """Automatically connect cameras using zone, floor, spatial proximity, or chain rules.

        Preserves all existing edges. Returns the number of newly added edges.
        """
        cfg = self._normalize_auto_link_rules(rules)
        if not cfg.get("enabled", True):
            return 0

        self._ensure_layout_positions()
        nodes = list(self._nodes.values())
        if len(nodes) < 2:
            return 0

        default_edge_raw = str(cfg.get("default_edge_type", "adjacent")).lower().strip()
        try:
            default_edge_type = EdgeType(default_edge_raw)
        except ValueError:
            default_edge_type = EdgeType.ADJACENT
        default_transit = float(cfg["default_transit_s"])
        max_dist = float(cfg["max_distance_px"])
        added = 0

        def _try_add(src: CameraNodeConfig, tgt: CameraNodeConfig, etype: EdgeType, typical_s: float) -> None:
            nonlocal added
            if src.camera_id == tgt.camera_id:
                return
            if self.get_edge(src.camera_id, tgt.camera_id) is not None:
                return
            min_s = 0.0
            typ_s = round(max(0.5, typical_s), 2)
            max_s = round(max(typ_s * 4.0, 30.0), 2)
            self.add_edge(
                CameraEdgeConfig(
                    source_camera_id=src.camera_id,
                    target_camera_id=tgt.camera_id,
                    edge_type=etype,
                    direction=EdgeDirection.BIDIRECTIONAL,
                    enabled=True,
                    expected_min_transition_s=min_s,
                    expected_typical_transition_s=typ_s,
                    expected_max_transition_s=max_s,
                )
            )
            added += 1

        # 1. Zone match (closest relationship: overlap)
        if cfg.get("match_zone", True):
            for i in range(len(nodes)):
                zi = (nodes[i].zone or "").strip().lower()
                if not zi:
                    continue
                for j in range(i + 1, len(nodes)):
                    zj = (nodes[j].zone or "").strip().lower()
                    if zi == zj:
                        _try_add(nodes[i], nodes[j], EdgeType.OVERLAP, min(default_transit, 2.0))

        # 2. Floor match (same floor cameras linked as adjacent/distance-scaled)
        if cfg.get("match_floor", True):
            for i in range(len(nodes)):
                fi = (nodes[i].floor or "").strip().lower()
                if not fi:
                    continue
                for j in range(i + 1, len(nodes)):
                    fj = (nodes[j].floor or "").strip().lower()
                    if fi == fj:
                        dist = math.hypot(
                            nodes[j].position_x - nodes[i].position_x,
                            nodes[j].position_y - nodes[i].position_y,
                        )
                        transit = max(1.5, min(25.0, dist / 80.0)) if dist > 1.0 else default_transit
                        _try_add(nodes[i], nodes[j], default_edge_type, transit)

        # 3. Spatial proximity linking on the logical map canvas
        if max_dist > 0.0:
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    dist = math.hypot(
                        nodes[j].position_x - nodes[i].position_x,
                        nodes[j].position_y - nodes[i].position_y,
                    )
                    if 1.0 < dist <= max_dist:
                        transit = max(1.5, min(30.0, dist / 80.0))
                        _try_add(nodes[i], nodes[j], default_edge_type, transit)

        # 4. Fallback chain if imported map still has zero edges so search works out of the box
        if cfg.get("connect_unlinked", True) and self.edge_count() == 0 and len(nodes) >= 2:
            for i in range(len(nodes) - 1):
                _try_add(nodes[i], nodes[i + 1], default_edge_type, default_transit)

        return added

    def merge_from(
        self,
        other: CameraGraph,
        auto_link: bool = True,
        rules: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, int, int]:
        """Merge another graph's cameras and edges into this graph.

        Returns (added_nodes, updated_nodes, added_edges).
        """
        added_nodes = 0
        updated_nodes = 0
        added_edges = 0
        for cid, node in other._nodes.items():
            if cid in self._nodes:
                updated_nodes += 1
            else:
                added_nodes += 1
            self.add_node(node)
        for edge in other._edges.values():
            if edge.source_camera_id in self._nodes and edge.target_camera_id in self._nodes:
                if edge.source_camera_id != edge.target_camera_id and self.get_edge(edge.source_camera_id, edge.target_camera_id) is None:
                    self.add_edge(edge)
                    added_edges += 1
        if auto_link:
            added_edges += self.auto_link_cameras(rules=rules)
        return added_nodes, updated_nodes, added_edges

    # --- Serialization ---

    def to_dict(self) -> dict:
        """Serialize the entire graph to a JSON-compatible dictionary."""
        return {
            "format": TOPOLOGY_FORMAT,
            "schema_version": TOPOLOGY_SCHEMA_VERSION,
            "cameras": [node.to_dict() for node in self._nodes.values()],
            "edges": [edge.to_dict() for edge in self._edges.values()],
            "background_map": self.background_map,
        }

    def to_standard_package(
        self,
        name: str = "Argus Topology Map",
        description: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        auto_link_rules: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """Export a portable, versioned Argus Topology Exchange package."""
        meta: Dict[str, Any] = {
            "name": str(name or "Argus Topology Map"),
            "description": str(description or ""),
            "coordinate_system": "canvas_px",
            "camera_count": self.node_count(),
            "edge_count": self.edge_count(),
        }
        if isinstance(metadata, dict):
            for k, v in metadata.items():
                if k not in meta:
                    meta[k] = v
        return {
            "format": TOPOLOGY_FORMAT,
            "schema_version": TOPOLOGY_SCHEMA_VERSION,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "metadata": meta,
            "auto_link_rules": self._normalize_auto_link_rules(auto_link_rules),
            "cameras": [node.to_dict() for node in self._nodes.values()],
            "edges": [edge.to_dict() for edge in self._edges.values()],
            "background_map": self.background_map,
        }

    @classmethod
    def from_standard_package(
        cls,
        data: dict,
        auto_link: bool = True,
        rules: Optional[Dict[str, Any]] = None,
    ) -> Tuple[CameraGraph, int]:
        """Parse either a standardized `argus.topology` package or legacy graph JSON.

        Returns (graph, auto_linked_edge_count).
        """
        if not isinstance(data, dict):
            raise ValueError("Topology package must be a JSON object")

        fmt = data.get("format")
        if fmt is not None and str(fmt).strip() != TOPOLOGY_FORMAT:
            raise ValueError(f"Unsupported topology format '{fmt}'; expected '{TOPOLOGY_FORMAT}'")

        raw_ver = data.get("schema_version", data.get("version", 1))
        try:
            ver = int(raw_ver)
        except (ValueError, TypeError):
            raise ValueError(f"Invalid schema_version: {raw_ver!r}")
        if ver < 1 or ver > TOPOLOGY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported topology schema_version {ver} (supported: 1..{TOPOLOGY_SCHEMA_VERSION})"
            )

        if not isinstance(data.get("cameras", []), list):
            raise ValueError("'cameras' must be a list")
        if not isinstance(data.get("edges", []), list):
            raise ValueError("'edges' must be a list")

        graph = cls.from_dict(data)
        embedded_rules = data.get("auto_link_rules") if isinstance(data.get("auto_link_rules"), dict) else {}
        effective_rules = dict(embedded_rules)
        if isinstance(rules, dict):
            effective_rules.update(rules)

        auto_linked = 0
        if auto_link:
            auto_linked = graph.auto_link_cameras(rules=effective_rules)
        return graph, auto_linked

    @classmethod
    def from_dict(cls, data: dict) -> CameraGraph:
        """Deserialize a graph from a dictionary."""
        graph = cls()
        graph.background_map = data.get("background_map")

        for cam_data in data.get("cameras", []):
            try:
                graph.add_node(CameraNodeConfig.from_dict(cam_data))
            except Exception as e:
                logger.warning(f"Skipping invalid camera during load: {e}")

        for edge_data in data.get("edges", []):
            try:
                graph.add_edge(CameraEdgeConfig.from_dict(edge_data))
            except ValueError as e:
                logger.warning(f"Skipping invalid edge during load: {e}")

        return graph

    def save(self, path: Union[str, Path]) -> None:
        """Save the graph configuration to a JSON file safely with atomic writes."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        tmp_path = file_path.with_suffix(".json.tmp")
        bak_path = file_path.with_suffix(".json.bak")
        
        # 1. Write to temp file
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            
        # 2. Validate written file
        try:
            with open(tmp_path, "r", encoding="utf-8") as f:
                json.load(f)
        except Exception as e:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(f"Failed to write valid JSON, write aborted: {e}")
            
        # 3. Create backup and replace
        if file_path.exists():
            file_path.replace(bak_path)
            
        tmp_path.replace(file_path)
        logger.info(f"Camera graph saved atomically to {file_path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> CameraGraph:
        """Load a graph configuration from a JSON file, with automatic backup recovery."""
        file_path = Path(path)
        bak_path = file_path.with_suffix(".json.bak")
        
        def _try_load(p: Path) -> Optional[CameraGraph]:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return cls.from_dict(data)
            except Exception as e:
                logger.error(f"Failed to load graph from {p}: {e}")
                return None

        if not file_path.is_file():
            if bak_path.is_file():
                logger.warning(f"Graph file missing at {file_path}, attempting to load backup...")
                graph = _try_load(bak_path)
                if graph:
                    return graph
            logger.info(f"No graph file at {file_path}, returning empty graph.")
            return cls()

        graph = _try_load(file_path)
        if graph:
            logger.info(
                f"Camera graph loaded from {file_path}: "
                f"{graph.node_count()} cameras, {graph.edge_count()} edges"
            )
            return graph
            
        # If primary load failed, try backup
        if bak_path.is_file():
            logger.warning(f"Primary graph load failed, attempting to recover from backup {bak_path}...")
            graph = _try_load(bak_path)
            if graph:
                logger.info(f"Successfully recovered graph from backup: {graph.node_count()} cameras, {graph.edge_count()} edges")
                return graph
                
        logger.error("Both primary and backup graph loads failed. Starting with empty graph.")
        return cls()
