import networkx as nx
import pandas as pd


class FraudGraph:
    """
    Creates and manages a fraud relationship graph.
    """

    def __init__(self):
        self.graph = nx.Graph()

    @staticmethod
    def _node_id(node_type, value):
        return f"{node_type}:{value}"

    def build_from_dataframe(self, df):
        """
        Build graph from transaction dataframe.
        """

        self.graph.clear()

        if df is None or df.empty:
            return self.graph

        for _, row in df.iterrows():

            transaction_id = row.get("transaction_id")
            card_id = row.get("card_id")
            device_id = row.get("device_id")
            merchant_id = row.get("merchant_id")
            is_fraud = row.get("is_fraud", 0)

            transaction_node = None
            card_node = None
            device_node = None
            merchant_node = None

            # Transaction node
            if pd.notna(transaction_id):
                transaction_node = self._node_id(
                    "transaction",
                    transaction_id
                )

                if pd.isna(is_fraud):
                    is_fraud = 0

                self.graph.add_node(
                    transaction_node,
                    node_type="transaction",
                    transaction_id=str(transaction_id),
                    is_fraud=int(is_fraud)
                )

            # Card node
            if pd.notna(card_id):
                card_node = self._node_id(
                    "card",
                    card_id
                )

                self.graph.add_node(
                    card_node,
                    node_type="card",
                    card_id=str(card_id)
                )

            # Device node
            if pd.notna(device_id):
                device_node = self._node_id(
                    "device",
                    device_id
                )

                self.graph.add_node(
                    device_node,
                    node_type="device",
                    device_id=str(device_id)
                )

            # Merchant node
            if pd.notna(merchant_id):
                merchant_node = self._node_id(
                    "merchant",
                    merchant_id
                )

                self.graph.add_node(
                    merchant_node,
                    node_type="merchant",
                    merchant_id=str(merchant_id)
                )

            # Relationships
            if card_node and device_node:
                self.graph.add_edge(
                    card_node,
                    device_node,
                    relationship="uses_device"
                )

            if card_node and transaction_node:
                self.graph.add_edge(
                    card_node,
                    transaction_node,
                    relationship="made_transaction"
                )

            if device_node and transaction_node:
                self.graph.add_edge(
                    device_node,
                    transaction_node,
                    relationship="initiated_transaction"
                )

            if transaction_node and merchant_node:
                self.graph.add_edge(
                    transaction_node,
                    merchant_node,
                    relationship="paid_merchant"
                )

        return self.graph

    def get_graph(self):
        return self.graph

    def summary(self):

        if self.graph.number_of_nodes() == 0:
            return {
                "nodes": 0,
                "edges": 0,
                "connected_components": 0
            }

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "connected_components": nx.number_connected_components(
                self.graph
            )
        }