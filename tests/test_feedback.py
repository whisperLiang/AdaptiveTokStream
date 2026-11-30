from fractions import Fraction

import pytest

from adaptivetokstream.config import Config
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.protocol import ACK, STATUS, Ack, Hello, Status, write_ack, write_status
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy
from adaptivetokstream.streaming import StreamSender


def setup_sender(prepared, fake_backend):
    b = fake_backend()
    hello = Hello(1, b.identity, b.capabilities, 16, 12, Fraction(30), prepared.pts_us, "vod", 100)
    prior = StagePriorEstimator()
    sender = StreamSender(hello, Config(), AdaptiveScheduler(Policy.FIXED, prior, prior))
    sender.offer(b.create_encoder().encode(prepared.batch(0, 1)))
    sender.sent(sender.message(0, 0))
    sender.sent(sender.message(0, 0))
    return sender


def test_duplicate_ack_is_idempotent_and_contiguous(prepared, fake_backend):
    sender = setup_sender(prepared, fake_backend)
    wire = sender.message(0, 0)
    sender.sent(wire)
    ack = write_ack((Ack(0, 6, 3, False),))
    for _ in range(2):
        sender.feedback(ACK, ack[5:], len(ack), 0.02)
    assert sender.pending[0].acked_offset == 6
    assert sender.pending[0].decoded_stage == 3
    assert sender.ledger.reverse_application_bytes == 2 * len(ack)
    status = write_status(Status(0, 132, 300_000, 1, 0, 0))
    sender.feedback(STATUS, status[5:], len(status), 0.05)
    assert not sender.pending


def test_ack_cannot_claim_bytes_only_enqueued(prepared, fake_backend):
    sender = setup_sender(prepared, fake_backend)
    wire = sender.message(0, 0)
    ack = write_ack((Ack(0, 6, 3, False),))
    with pytest.raises(ValueError, match="TCP"):
        sender.feedback(ACK, ack[5:], len(ack), 0.02)
    sender.sent(wire)
    invalid = write_ack((Ack(0, 2, 3, False),))
    with pytest.raises(ValueError, match="unavailable"):
        sender.feedback(ACK, invalid[5:], len(invalid), 0.03)
