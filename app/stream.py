"""Turn one question's progress into a stream: the work runs on its own thread and its events are read as they come.

An event is a small dict with a "type": "stage" (a step began), "search" (a follow-up search the model ran), "text"
(more of the answer), "answer" (the answer with its references, before the claim check), and last either "done" (the
finished answer) or "error".
"""
import logging
import queue
import threading
from typing import Callable, Iterator

from app.llm import LLMError, LLMRefusal, LLMTransient, LLMUnavailable, error_message

log = logging.getLogger(__name__)

Emit = Callable[[dict], None]


class ClientGone(Exception):
    """Raised inside the work when nobody is reading its events any more, so that it stops at its next step."""


def _error(e: Exception) -> dict:
    if isinstance(e, LLMError):
        kind = ("unavailable" if isinstance(e, LLMUnavailable) else "transient" if isinstance(e, LLMTransient)
                else "refused" if isinstance(e, LLMRefusal) else "failed")
        return {"type": "error", "error": kind, "detail": error_message(e)}
    log.error("a streamed question failed (%s)", type(e).__name__)  # the type only: a message can hold paths or text
    return {"type": "error", "error": "failed", "detail": "The server could not answer this question."}


def events(run: Callable[[Emit], object]) -> Iterator[dict]:
    """Call run(emit) on a new thread and yield what it emits, then "done" with its result, or "error".

    When the reader stops early (the browser left), the next emit raises ClientGone in the work, which ends it before
    its next model call.
    """
    pending: queue.Queue[dict | None] = queue.Queue()
    gone = threading.Event()

    def emit(event: dict) -> None:
        if gone.is_set():
            raise ClientGone()
        pending.put(event)

    def work() -> None:
        try:
            pending.put({"type": "done", "answer": run(emit)})
        except ClientGone:
            pass
        except Exception as e:  # whatever went wrong, the reader is told and the stream ends
            pending.put(_error(e))
        finally:
            pending.put(None)

    threading.Thread(target=work, name="ask-stream", daemon=True).start()
    try:
        while (event := pending.get()) is not None:
            yield event
    finally:
        gone.set()
