"""One ordered Ethernet capture per session. No capture privileges are used."""

import csv
import struct
from collections import Counter
from datetime import UTC, datetime
from uuid import uuid4

import dpkt

from ..common.contracts import FeatureWindow, uuid7
from ..common.schema import DHCP, window_schema


def decode(packet):
    frame = dpkt.ethernet.Ethernet(packet)
    arp = 0
    dhcp = None
    layer = frame.data
    if frame.type == dpkt.ethernet.ETH_TYPE_ARP or isinstance(layer, dpkt.arp.ARP):
        if not isinstance(layer, dpkt.arp.ARP) or layer.op not in (1, 2):
            raise ValueError("ARP")
        arp = layer.op
    if frame.type == dpkt.ethernet.ETH_TYPE_IP and not isinstance(layer, dpkt.ip.IP):
        raise ValueError("IPv4")
    if isinstance(layer, dpkt.ip.IP) and layer.p == 17:
        udp = layer.data
        if not isinstance(udp, dpkt.udp.UDP):
            raise ValueError("UDP")
        if {udp.sport, udp.dport} & {67, 68}:
            message = dpkt.dhcp.DHCP(udp.data)
            values = [v for k, v in message.opts if k == 53]
            if len(values) != 1 or len(values[0]) != 1 or not 1 <= values[0][0] <= 8:
                raise ValueError("DHCP")
            dhcp = DHCP[values[0][0] - 1]
    destination = (
        "broadcast"
        if frame.dst == b"\xff" * 6
        else ("multicast" if frame.dst[0] & 1 else "unicast")
    )
    return frame.src, destination, arp, dhcp


def generate(reader, source, seconds, history, session):
    schema = window_schema(seconds, history)
    seen = {}
    start = last = None

    def close(end, complete):
        active = {src for src, stamp in seen.items() if stamp >= start - history}
        fresh = len(set(sizes) - active)
        quality = (
            "invalid" if totals["bad"] else ("valid" if complete and sizes else "insufficient")
        )
        if quality == "valid":
            seen.clear()
            seen.update({k: v for k, v in prior.items() if k in active})
            seen.update(current)
        vals = (
            totals["n"],
            sum(sizes.values()),
            totals["broadcast"],
            totals["broadcast"] / seconds,
            totals[1] + totals[2],
            (totals[1] + totals[2]) / seconds,
            totals[1],
            totals[2],
            len(sizes),
            fresh,
            totals["n"] / len(sizes) if sizes else None,
            max(sizes.values(), default=None),
            *(totals[key] / seconds for key in DHCP),
        )
        return FeatureWindow(
            window_id=uuid7(),
            session_id=session,
            source_id=source,
            start=datetime.fromtimestamp(start, UTC),
            end=datetime.fromtimestamp(end, UTC),
            schema_version=schema.version,
            names=schema.names,
            values=vals,
            quality=quality,
        )

    for stamp, packet in reader:
        stamp = float(stamp)
        if last is not None and stamp < last:
            raise ValueError("Zaman sırasına uymayan kayıt")
        last = stamp
        if start is None or stamp >= start + seconds:
            if start is not None:
                yield close(start + seconds, True)
            start = (
                stamp if start is None else start + int((stamp - start) // seconds) * seconds
            )
            totals = Counter()
            sizes = Counter()
            current = {}
            prior = seen.copy()
        try:
            src, kind, arp, dhcp = decode(packet)
        except (dpkt.Error, ValueError, IndexError, struct.error):
            totals["bad"] += 1
            continue
        totals["n"] += 1
        totals[kind] += 1
        totals[arp] += 1
        totals[dhcp] += 1
        sizes[src] += len(packet)
        current[src] = stamp
    if start is not None:
        yield close(start + seconds, False)


def extract(capture, output, seconds=2, history=60):
    output.mkdir(parents=True)
    counts = Counter()
    with (
        capture.open("rb") as f,
        (output / "windows.jsonl").open("x", encoding="utf-8") as log,
        (output / "features.csv").open("x", encoding="utf-8", newline="") as table,
    ):
        magic = f.read(4)
        f.seek(0)
        reader = dpkt.pcapng.Reader(f) if magic == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(f)
        if reader.datalink() != dpkt.pcap.DLT_EN10MB:
            raise ValueError("Yalnızca tek arayüzlü Ethernet kayıtları destekleniyor")
        writer = csv.writer(table)
        writer.writerow(
            [
                "session_id",
                "window_id",
                "start",
                "end",
                *window_schema(seconds, history).names,
                "label",
            ]
        )
        for w in generate(reader, capture.name, seconds, history, uuid4()):
            counts[w.quality] += 1
            log.write(w.model_dump_json() + "\n")
            if w.quality == "valid":
                writer.writerow(
                    [
                        w.session_id,
                        w.window_id,
                        w.start.isoformat(),
                        w.end.isoformat(),
                        *w.values,
                        "",
                    ]
                )
    if not counts:
        raise ValueError("Boş kayıt")
    return dict(counts)
