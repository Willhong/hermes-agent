"""Private host binding for approvals owned by a registered delegated run."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

_child_approval_factory = ContextVar('child_approval_factory', default=None)


@contextmanager
def bind_child_approval_factory(factory):
    token = _child_approval_factory.set(factory)
    try:
        yield
    finally:
        _child_approval_factory.reset(token)


def child_approval_scope(child, parent, subagent_id):
    factory = _child_approval_factory.get()
    return nullcontext() if factory is None else factory(child, parent, subagent_id)
