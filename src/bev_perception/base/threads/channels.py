"""How threads hand data to each other.

Two kinds of channel, picked by what the receiver may miss:

  queue.Queue(maxsize)  every item arrives, in order (reader -> detector). When it is full the
                        sender waits: backpressure, so a fast reader can't fill the memory.
  Mailbox               only the newest item is kept (-> visualizer). The sender never waits,
                        so a slow display can never slow the detector down; it skips frames instead.

END is sent once when a stream is finished. `put` and `get` give up when the shared stop
event is set, so no thread can hang on a full or empty queue after another one failed.
"""

import queue
import threading

END = object()  # end of stream


def put(channel: queue.Queue, item, stop: threading.Event, poll_s: float) -> bool:
    """Put `item` into a bounded queue, waiting while it is full. False if stopped first.
    poll_s: how often the wait checks the stop event (pipeline.stop_poll_s)."""
    while not stop.is_set():
        try:
            channel.put(item, timeout=poll_s)
            return True
        except queue.Full:
            continue
    return False


def get(channel: queue.Queue, stop: threading.Event, poll_s: float):
    """Next item of a queue, waiting while it is empty. END if stopped first."""
    while not stop.is_set():
        try:
            return channel.get(timeout=poll_s)
        except queue.Empty:
            continue
    return END


class Mailbox:
    """Holds only the newest item. put() never waits; an unread item is replaced (and counted).

    close() marks the end of the stream: get() then returns the last item if it is still
    unread, and END after that.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._item = None
        self._has_item = False
        self._closed = False
        self.delivered = 0  # items get() returned
        self.dropped = 0  # items replaced before anyone read them

    def put(self, item) -> None:
        with self._condition:
            if self._has_item:
                self.dropped += 1
            self._item, self._has_item = item, True
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify()

    def get(self, timeout: float):
        """The newest item; None if nothing new arrived within `timeout` s; END when closed."""
        with self._condition:
            if not self._has_item and not self._closed:
                self._condition.wait(timeout)
            if self._has_item:
                item, self._item, self._has_item = self._item, None, False
                self.delivered += 1
                return item
            return END if self._closed else None
