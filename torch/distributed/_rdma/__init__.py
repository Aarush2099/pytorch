import torch


_HAS_BINDINGS = hasattr(torch._C, "_rdma_init")

if _HAS_BINDINGS:
    torch._C._rdma_init()
    from torch._C._distributed_rdma import has_dmabuf, RdmaError, unavailable_reason


__all__ = [
    "RdmaError",
    "has_dmabuf",
    "is_available",
    "unavailable_reason",
]


def is_available() -> bool:
    return _HAS_BINDINGS and torch._C._distributed_rdma.is_available()
