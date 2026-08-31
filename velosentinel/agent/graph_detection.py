"""
NetworkX graph fraud detection over transaction entities.
"""
from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import pandas as pd

from agent.risk_types import RiskSignal, clamp01


@dataclass
class GraphRiskProfile:
    component_id: int
    risk_score: float
    reason: str
    node_count: int
    transaction_count: int
    card_count: int
    device_count: int
    ip_count: int
    max_entity_degree: int

    def to_dict(self) -> dict:
        return {
            "component_id": self.component_id,
            "risk_score": self.risk_score,
            "reason": self.reason,
            "node_count": self.node_count,
            "transaction_count": self.transaction_count,
            "card_count": self.card_count,
            "device_count": self.device_count,
            "ip_count": self.ip_count,
            "max_entity_degree": self.max_entity_degree,
        }


class GraphFraudDetector:
    def build_graph(self, df: pd.DataFrame) -> nx.Graph:
        graph = nx.Graph()
        if df is None or df.empty:
            return graph

        for _, row in df.iterrows():
            transaction_id = str(row.get("transaction_id", f"row_{len(graph)}"))
            tx_node = self._node("tx", transaction_id)
            graph.add_node(
                tx_node,
                node_type="transaction",
                transaction_id=transaction_id,
                amount=row.get("amount"),
                timestamp=row.get("timestamp"),
            )
            for entity_type, column in (
                ("card", "card_id"),
                ("device", "device_id"),
                ("ip", "ip"),
            ):
                value = row.get(column)
                if self._missing(value):
                    continue
                entity_node = self._node(entity_type, value)
                graph.add_node(entity_node, node_type=entity_type, value=str(value))
                graph.add_edge(tx_node, entity_node, edge_type="uses")
        return graph

    def detect_fraud_components(self, graph: nx.Graph) -> list[GraphRiskProfile]:
        profiles = []
        for component_id, nodes in enumerate(nx.connected_components(graph)):
            profiles.append(self._profile_component(graph, component_id, nodes))
        return sorted(profiles, key=lambda profile: profile.risk_score, reverse=True)

    def score_row(self, row, graph: nx.Graph | None = None) -> RiskSignal:
        if graph is None:
            return RiskSignal(
                source="graph_agent",
                score=0.0,
                weight=0.0,
                reason="Graph not available; graph signal skipped",
            )

        candidate_nodes = [
            self._node("card", row.get("card_id")),
            self._node("device", row.get("device_id")),
            self._node("ip", row.get("ip")),
        ]
        candidate_nodes = [node for node in candidate_nodes if node in graph]
        if not candidate_nodes:
            return RiskSignal(
                source="graph_agent",
                score=0.0,
                weight=1.15,
                reason="No graph links for transaction entities",
            )

        profiles = []
        seen_components = set()
        for node in candidate_nodes:
            component_nodes = frozenset(nx.node_connected_component(graph, node))
            if component_nodes in seen_components:
                continue
            seen_components.add(component_nodes)
            profiles.append(self._profile_component(graph, len(seen_components) - 1, component_nodes))

        best_profile = max(profiles, key=lambda profile: profile.risk_score)
        return RiskSignal(
            source="graph_agent",
            score=best_profile.risk_score,
            weight=1.15,
            reason=best_profile.reason,
            metadata=best_profile.to_dict(),
        )

    def _profile_component(
        self,
        graph: nx.Graph,
        component_id: int,
        nodes: Iterable[str],
    ) -> GraphRiskProfile:
        nodes = list(nodes)
        typed = {
            "transaction": [],
            "card": [],
            "device": [],
            "ip": [],
        }
        for node in nodes:
            node_type = graph.nodes[node].get("node_type")
            if node_type in typed:
                typed[node_type].append(node)

        entity_nodes = typed["card"] + typed["device"] + typed["ip"]
        entity_degrees = [graph.degree(node) for node in entity_nodes]
        max_entity_degree = max(entity_degrees or [0])
        shared_entities = sum(1 for degree in entity_degrees if degree >= 2)

        tx_count = len(typed["transaction"])
        card_count = len(typed["card"])
        device_count = len(typed["device"])
        ip_count = len(typed["ip"])

        tx_score = min(0.30, tx_count / 12.0)
        shared_score = min(0.25, shared_entities / 4.0)
        degree_score = min(0.30, max(0, max_entity_degree - 1) / 6.0)
        bridge_score = 0.0
        if card_count >= 3 and (device_count <= 2 or ip_count <= 2):
            bridge_score = 0.25

        risk_score = clamp01(tx_score + shared_score + degree_score + bridge_score)
        reason_parts = []
        if tx_count >= 4:
            reason_parts.append(f"{tx_count} linked transactions")
        if shared_entities:
            reason_parts.append(f"{shared_entities} shared entities")
        if max_entity_degree >= 3:
            reason_parts.append(f"entity degree {max_entity_degree}")
        if bridge_score:
            reason_parts.append("many cards share few devices or IPs")
        reason = ", ".join(reason_parts) if reason_parts else "Sparse graph component"

        return GraphRiskProfile(
            component_id=component_id,
            risk_score=risk_score,
            reason=reason,
            node_count=len(nodes),
            transaction_count=tx_count,
            card_count=card_count,
            device_count=device_count,
            ip_count=ip_count,
            max_entity_degree=max_entity_degree,
        )

    def _node(self, node_type, value) -> str:
        return f"{node_type}:{value}"

    def _missing(self, value) -> bool:
        return value is None or pd.isna(value) or str(value).strip() == ""
