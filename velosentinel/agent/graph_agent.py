"""
Agent wrapper for NetworkX graph fraud detection.
"""
import networkx as nx
import pandas as pd

from agent.graph_detection import GraphFraudDetector
from agent.risk_types import RiskSignal


class GraphAgent:
    def __init__(self, detector: GraphFraudDetector | None = None):
        self.detector = detector or GraphFraudDetector()
        self.graph = None
        self._node_profiles = {}

    def fit(self, df: pd.DataFrame):
        self.graph = self.detector.build_graph(df)
        self._node_profiles = {}
        for component_id, nodes in enumerate(nx.connected_components(self.graph)):
            profile = self.detector._profile_component(self.graph, component_id, nodes)
            for node in nodes:
                self._node_profiles[node] = profile
        return self

    def assess(
        self,
        row,
        graph: nx.Graph | None = None,
        history: pd.DataFrame | None = None,
    ) -> RiskSignal:
        active_graph = graph or self.graph
        if active_graph is None and history is not None:
            self.fit(history)
            active_graph = self.graph
        if active_graph is self.graph and self._node_profiles:
            return self._cached_assessment(row)
        return self.detector.score_row(row, active_graph)

    def _cached_assessment(self, row) -> RiskSignal:
        candidate_nodes = [
            self.detector._node("card", row.get("card_id")),
            self.detector._node("device", row.get("device_id")),
            self.detector._node("ip", row.get("ip")),
        ]
        profiles = [
            self._node_profiles[node]
            for node in candidate_nodes
            if node in self._node_profiles
        ]
        if not profiles:
            return RiskSignal(
                source="graph_agent",
                score=0.0,
                weight=1.15,
                reason="No graph links for transaction entities",
            )
        best_profile = max(profiles, key=lambda profile: profile.risk_score)
        return RiskSignal(
            source="graph_agent",
            score=best_profile.risk_score,
            weight=1.15,
            reason=best_profile.reason,
            metadata=best_profile.to_dict(),
        )
