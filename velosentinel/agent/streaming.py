"""
Real-time transaction streaming engine.
"""

import random
import time
from datetime import datetime
from typing import Any, Dict, List


class TransactionStream:
    """
    Simulates a real-time stream of transactions.
    """

    def __init__(
        self,
        transactions: List[Dict[str, Any]],
        delay: float = 1.0,
    ):
        self.transactions = transactions
        self.delay = delay
        self.index = 0
        self.running = False

    def reset(self):
        """Reset stream to the beginning."""
        self.index = 0

    def has_next(self) -> bool:
        """Check if more transactions are available."""
        return self.index < len(self.transactions)

    def next_transaction(self) -> Dict[str, Any]:
        """Get the next transaction."""

        if not self.has_next():
            raise StopIteration("No more transactions available")

        transaction = self.transactions[self.index]
        self.index += 1

        return transaction

    def stream(self):
        """Yield transactions one by one."""

        self.running = True

        while self.running and self.has_next():
            transaction = self.next_transaction()

            yield transaction

            if self.delay > 0:
                time.sleep(self.delay)

    def stop(self):
        """Stop the transaction stream."""
        self.running = False


class LiveTransactionGenerator:
    """
    Generates synthetic live transactions for demonstration.
    """

    def __init__(self):
        self.counter = 0

    def generate(self) -> Dict[str, Any]:
        """Generate one synthetic transaction."""

        self.counter += 1

        amount = round(
            random.lognormvariate(7, 1.2),
            2,
        )

        is_suspicious = random.random() < 0.15

        if is_suspicious:
            amount *= random.uniform(3, 10)

        transaction = {
            "transaction_id": f"LIVE-{self.counter:06d}",
            "timestamp": datetime.now().isoformat(),
            "amount": round(amount, 2),
            "sender_id": f"user_{random.randint(1, 500)}",
            "receiver_id": f"merchant_{random.randint(1, 200)}",
            "transaction_type": random.choice(
                [
                    "card_payment",
                    "bank_transfer",
                    "upi",
                    "wallet",
                ]
            ),
            "location": random.choice(
                [
                    "Mumbai",
                    "Delhi",
                    "Bangalore",
                    "Hyderabad",
                    "Chennai",
                ]
            ),
            "is_live": True,
        }

        return transaction