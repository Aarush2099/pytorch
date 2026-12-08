from enum import IntEnum

import torch


_HAS_BINDINGS = hasattr(torch._C, "_rdma_init")

if _HAS_BINDINGS:
    torch._C._rdma_init()
    from torch._C._distributed_rdma import (
        Context,
        Device,
        DeviceAttr,
        get_device_list,
        has_dmabuf,
        open_device,
        PortAttr,
        RdmaError,
        unavailable_reason,
    )


__all__ = [
    "Context",
    "Device",
    "DeviceAttr",
    "LinkLayer",
    "MTU",
    "PortAttr",
    "PortState",
    "RdmaError",
    "get_device_list",
    "has_dmabuf",
    "is_available",
    "open_device",
    "unavailable_reason",
]


class MTU(IntEnum):
    MTU_256 = 1
    MTU_512 = 2
    MTU_1024 = 3
    MTU_2048 = 4
    MTU_4096 = 5


class PortState(IntEnum):
    NOP = 0
    DOWN = 1
    INIT = 2
    ARMED = 3
    ACTIVE = 4
    ACTIVE_DEFER = 5


class LinkLayer(IntEnum):
    UNSPECIFIED = 0
    INFINIBAND = 1
    ETHERNET = 2


def is_available() -> bool:
    return _HAS_BINDINGS and torch._C._distributed_rdma.is_available()
