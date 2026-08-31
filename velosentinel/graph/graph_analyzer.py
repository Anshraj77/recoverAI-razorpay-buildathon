import networkx as nx


class GraphAnalyzer:
    """
    Analyzes fraud relationship graphs to identify
    suspicious devices, cards, and fraud clusters.
    """

    def __init__(
        self,
        graph,
        high_card_count=3,
        high_device_count=3,
        fraud_cluster_threshold=5,
    ):
        self.graph = graph
        self.high_card_count = high_card_count
        self.high_device_count = high_device_count
        self.fraud_cluster_threshold = fraud_cluster_threshold

    def analyze_transaction(self, transaction_id):
        """
        Analyze graph relationships surrounding a transaction.
        """

        transaction_node = f"transaction:{transaction_id}"

        if transaction_node not in self.graph:
            return self._empty_result(
                "Transaction not found in graph"
            )

        component = self._get_component(transaction_node)

        cards = [
            node
            for node in component
            if self.graph.nodes[node].get("node_type") == "card"
        ]

        devices = [
            node
            for node in component
            if self.graph.nodes[node].get("node_type") == "device"
        ]

        transactions = [
            node
            for node in component
            if self.graph.nodes[node].get("node_type") == "transaction"
        ]

        merchants = [
            node
            for node in component
            if self.graph.nodes[node].get("node_type") == "merchant"
        ]

        reasons = []
        risk_score = 0.0

        # Check devices connected to multiple cards
        suspicious_devices = 0

        for device in devices:

            connected_cards = self._connected_nodes_by_type(
                device,
                "card"
            )

            if len(connected_cards) >= self.high_card_count:

                suspicious_devices += 1

                reasons.append(
                    f"Device {device.split(':', 1)[1]} "
                    f"is connected to {len(connected_cards)} cards"
                )

                risk_score += min(
                    0.30,
                    0.05 * len(connected_cards)
                )

        # Check cards connected to multiple devices
        suspicious_cards = 0

        for card in cards:

            connected_devices = self._connected_nodes_by_type(
                card,
                "device"
            )

            if len(connected_devices) >= self.high_device_count:

                suspicious_cards += 1

                reasons.append(
                    f"Card {card.split(':', 1)[1]} "
                    f"is connected to {len(connected_devices)} devices"
                )

                risk_score += min(
                    0.20,
                    0.04 * len(connected_devices)
                )

        # Analyze cluster size
        cluster_size = len(component)

        if cluster_size >= self.fraud_cluster_threshold:

            reasons.append(
                f"Transaction belongs to a connected cluster "
                f"of {cluster_size} entities"
            )

            risk_score += min(
                0.25,
                cluster_size / 100
            )

        # Count known fraudulent transactions
        fraud_transactions = []

        for node in transactions:

            if self.graph.nodes[node].get("is_fraud", 0) == 1:
                fraud_transactions.append(node)

        if fraud_transactions:

            reasons.append(
                f"Connected to {len(fraud_transactions)} "
                f"known fraudulent transactions"
            )

            risk_score += min(
                0.35,
                0.10 * len(fraud_transactions)
            )

        risk_score = min(1.0, risk_score)

        fraud_ring_detected = (
            suspicious_devices > 0
            or suspicious_cards > 0
            or (
                cluster_size >= self.fraud_cluster_threshold
                and len(fraud_transactions) > 0
            )
        )

        if not reasons:
            reasons.append(
                "No significant suspicious graph relationships detected"
            )

        return {
            "transaction_id": str(transaction_id),
            "graph_risk_score": round(risk_score, 4),
            "connected_cards": len(cards),
            "connected_devices": len(devices),
            "connected_transactions": len(transactions),
            "connected_merchants": len(merchants),
            "cluster_size": cluster_size,
            "fraud_transactions_in_cluster": len(fraud_transactions),
            "fraud_ring_detected": fraud_ring_detected,
            "risk_reasons": reasons,
        }

    def _get_component(self, node):

        for component in nx.connected_components(self.graph):
            if node in component:
                return component

        return set()

    def _connected_nodes_by_type(self, node, node_type):

        result = []

        for neighbor in self.graph.neighbors(node):

            if (
                self.graph.nodes[neighbor].get("node_type")
                == node_type
            ):
                result.append(neighbor)

        return result

    @staticmethod
    def _empty_result(reason):

        return {
            "transaction_id": None,
            "graph_risk_score": 0.0,
            "connected_cards": 0,
            "connected_devices": 0,
            "connected_transactions": 0,
            "connected_merchants": 0,
            "cluster_size": 0,
            "fraud_transactions_in_cluster": 0,
            "fraud_ring_detected": False,
            "risk_reasons": [reason],
        }