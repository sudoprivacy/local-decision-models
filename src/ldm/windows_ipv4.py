"""Read active IPv4 unicast addresses and prefixes in one Windows IP Helper snapshot."""

import ctypes as ct
import socket
from ctypes import wintypes as wt


class SocketAddress(ct.Structure):
    _fields_ = [("sockaddr", ct.c_void_p), ("length", ct.c_int)]


class UnicastAddress(ct.Structure):
    pass


UnicastAddress._fields_ = [
    ("length", wt.ULONG), ("flags", wt.DWORD), ("next", ct.POINTER(UnicastAddress)),
    ("address", SocketAddress), ("prefix_origin", ct.c_int), ("suffix_origin", ct.c_int),
    ("dad_state", ct.c_int), ("valid_lifetime", wt.ULONG), ("preferred_lifetime", wt.ULONG),
    ("lease_lifetime", wt.ULONG), ("prefix_length", ct.c_ubyte),
]


class Adapter(ct.Structure):
    pass


Adapter._fields_ = [
    ("length", wt.ULONG), ("index", wt.DWORD), ("next", ct.POINTER(Adapter)),
    ("name", ct.c_void_p), ("unicast", ct.POINTER(UnicastAddress)), ("anycast", ct.c_void_p),
    ("multicast", ct.c_void_p), ("dns_servers", ct.c_void_p), ("dns_suffix", ct.c_void_p),
    ("description", ct.c_void_p), ("friendly_name", ct.c_void_p), ("physical_address", ct.c_ubyte * 8),
    ("physical_address_length", wt.ULONG), ("flags", wt.ULONG), ("mtu", wt.ULONG),
    ("type", wt.ULONG), ("oper_status", ct.c_int),
]

_get_adapters = ct.WinDLL("iphlpapi").GetAdaptersAddresses
_get_adapters.argtypes = [wt.ULONG, wt.ULONG, ct.c_void_p, ct.c_void_p, ct.POINTER(wt.ULONG)]
_get_adapters.restype = wt.ULONG

# Skip anycast, multicast, DNS servers and friendly names. DNS suffixes and
# other DNS metadata are separate in the Windows SDK (iptypes.h).
_BASE_FLAGS = 0x02 | 0x04 | 0x08 | 0x20
_GAA_FLAG_SKIP_DNS_INFO = 0x0800


def _snapshot(flags):
    size = wt.ULONG(15 * 1024)
    for _ in range(3):
        buf = ct.create_string_buffer(size.value)
        result = _get_adapters(socket.AF_INET, flags, None, buf, ct.byref(size))
        if result != 111:  # ERROR_BUFFER_OVERFLOW
            break
    return result, buf


def active_ipv4():
    """Return (address, prefix length) for every active adapter in the current snapshot."""
    result, buf = _snapshot(_BASE_FLAGS | _GAA_FLAG_SKIP_DNS_INFO)
    if result == 87:  # ERROR_INVALID_PARAMETER on systems without this flag
        result, buf = _snapshot(_BASE_FLAGS)
    if result == 232:  # ERROR_NO_DATA
        return []
    if result:
        raise ct.WinError(result)
    entries = []
    link = ct.cast(buf, ct.POINTER(Adapter))
    while link:
        adapter = link.contents
        if adapter.length < Adapter.oper_status.offset + ct.sizeof(ct.c_int):
            raise OSError("Incomplete Windows adapter record")
        item = adapter.unicast if adapter.oper_status == 1 else None  # IfOperStatusUp
        while item:
            row = item.contents
            if row.length < UnicastAddress.prefix_length.offset + 1 or row.address.length < 16 or not row.address.sockaddr:
                raise OSError("Incomplete Windows unicast record")
            sa = ct.string_at(row.address.sockaddr, 8)
            if int.from_bytes(sa[:2], "little") == socket.AF_INET:
                entries.append((socket.inet_ntoa(sa[4:8]), row.prefix_length))
            item = row.next
        link = adapter.next
    return entries
