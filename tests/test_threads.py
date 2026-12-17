"""Threads and channels: backpressure, newest-only mailbox, stop, error hand-off."""

import queue
import threading

import torch

from bev_perception.base.common.device import get_device
from bev_perception.base.threads.channels import END, Mailbox, get, put
from bev_perception.base.threads.stage import Stage

POLL_S = 0.01  # tests: check the stop event often


def test_mailbox_keeps_only_newest_and_closes():
    mailbox = Mailbox()
    assert mailbox.get(timeout=0.01) is None
    for item in range(5):
        mailbox.put(item)
    mailbox.close()
    assert mailbox.get(timeout=0.01) == 4  # the last item survives close()
    assert mailbox.get(timeout=0.01) is END
    assert mailbox.dropped == 4


def test_put_gives_up_when_stopped():
    channel, stop = queue.Queue(maxsize=1), threading.Event()
    assert put(channel=channel, item=1, stop=stop, poll_s=POLL_S)
    stop.set()
    assert not put(channel=channel, item=2, stop=stop, poll_s=POLL_S)  # full and stopped
    assert get(queue.Queue(), stop, POLL_S) is END


def test_stage_error_sets_stop():
    class Failing(Stage):
        def work(self):
            raise ValueError("boom")

    stop = threading.Event()
    stage = Failing("failing", stop, POLL_S)
    stage.start()
    stage.join()
    assert stop.is_set()
    assert isinstance(stage.error, ValueError)


def test_gpu_tensor_crosses_threads_in_order():
    """A producer stage makes tensors on the run's device; the consumer gets them in order."""
    device = get_device()
    channel, stop = queue.Queue(maxsize=2), threading.Event()

    class Producer(Stage):
        def work(self):
            for k in range(6):
                put(
                    channel=channel,
                    item=torch.full((3,), k, device=device),
                    stop=stop,
                    poll_s=POLL_S,
                )
            put(channel=channel, item=END, stop=stop, poll_s=POLL_S)

    producer = Producer("producer", stop, POLL_S)
    producer.start()
    received = []
    while (item := get(channel, stop, POLL_S)) is not END:
        assert item.device.type == device.type
        received.append(int(item[0].item()))
    producer.join()
    assert producer.error is None and received == list(range(6))
