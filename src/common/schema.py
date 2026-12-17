"""The feature order is part of a versioned, shared contract."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Schema:
    version: str
    names: tuple[str, ...]
    units: tuple[str, ...]


FLOW = Schema(
    "bccc-flow-18.v1",
    (
        "time_delta",
        "num_frame",
        "sum_frame_len",
        "sum_frame_len_div_time",
        "mean_frame_len",
        "max_frame_len",
        "min_frame_len",
        "std_frame_len",
        "num_arp_frame",
        "arp_request_count",
        "arp_reply_count",
        "arp_gratuitous_count",
        "num_dhcp_frame",
        "num_stp_frame",
        "num_cdp_frame",
        "num_llc_frame",
        "num_loop_frame",
        "l2_protocol_diversity",
    ),
    (
        "source_time",
        "count",
        "bytes",
        "bytes/source_time",
        *("bytes",) * 4,
        *("count",) * 10,
    ),
)

DHCP = ("discover", "offer", "request", "decline", "ack", "nak", "release", "inform")


def window_schema(seconds: int, history: int) -> Schema:
    if seconds < 1 or history < 1:
        raise ValueError("Pencere ve geçmiş süreleri pozitif olmalı")
    return Schema(
        f"broadcast.v1.{seconds}s.{history}s",
        (
            "packet_count",
            "byte_count",
            "broadcast_count",
            "broadcast_per_s",
            "arp_count",
            "arp_per_s",
            "arp_request_count",
            "arp_reply_count",
            "source_count",
            "new_source_count",
            "mean_packets_per_source",
            "max_bytes_per_source",
            *(f"dhcp_{msg}_per_s" for msg in DHCP),
        ),
        (
            "count",
            "bytes",
            "count",
            "1/s",
            "count",
            "1/s",
            *("count",) * 4,
            "packets/source",
            "bytes/source",
            *("1/s",) * 8,
        ),
    )


def resolve(version: str) -> Schema:
    if version == FLOW.version:
        return FLOW
    import re

    if match := re.fullmatch(r"broadcast\.v1\.([1-9]\d*)s\.([1-9]\d*)s", version):
        return window_schema(*map(int, match.groups()))
    raise ValueError(f"Desteklenmeyen şema: {version}")
