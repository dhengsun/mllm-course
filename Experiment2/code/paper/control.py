"""Cooperative stop points between operations, never during a file transfer."""

from contextvars import ContextVar

stop_requested = ContextVar("stop_requested", default=None)


class Stopped(Exception):
    pass


def checkpoint():
    event = stop_requested.get()
    if event and event.is_set():
        raise Stopped
