"""A pipeline stage: one worker thread with a shared stop event and error hand-off.

Python lets an exception in a thread end that thread silently while the others keep waiting.
Here an exception in `work()` is stored on the stage and sets the shared stop event, so every
other stage gives up its waits (channels.put / get) and the runner re-raises it on the main
thread.

GPU work in a stage: torch releases the GIL inside its operators (and GPU kernels run
asynchronously), so a GPU stage and the CPU stages (video decode, tracking, writing) overlap. A stage that owns GPU tensors keeps them;
it hands on either new tensors it will not change again, or CPU copies.
"""

import threading


class PipelineStopped(Exception):
    """Raised by a wait that gave up because the pipeline is stopping: not an error."""


class Stage(threading.Thread):
    """Subclasses implement work(); they stop early when `self.stop` is set."""

    def __init__(self, name: str, stop: threading.Event, poll_s: float):
        # daemon: if the main thread dies anyway, the process can still exit
        super().__init__(name=name, daemon=True)
        self.stop = stop
        self.poll_s = poll_s  # how often waits on queues check `stop` (pipeline.stop_poll_s)
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.work()
        except PipelineStopped:  # another stage failed or the user quit: just end
            return
        except BaseException as error:  # any failure is handed to the main thread
            self.error = error
            self.stop.set()

    def work(self) -> None:
        raise NotImplementedError
