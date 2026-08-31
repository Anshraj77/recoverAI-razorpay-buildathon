from agent.streaming import TransactionStream, LiveTransactionGenerator


def test_live_generator():
    generator = LiveTransactionGenerator()

    transaction = generator.generate()

    assert transaction is not None
    assert "transaction_id" in transaction
    assert "amount" in transaction
    assert transaction["is_live"] is True


def test_transaction_stream():
    transactions = [
        {"transaction_id": "1", "amount": 100},
        {"transaction_id": "2", "amount": 200},
    ]

    stream = TransactionStream(
        transactions,
        delay=0,
    )

    first = stream.next_transaction()

    assert first["transaction_id"] == "1"
    assert stream.has_next() is True