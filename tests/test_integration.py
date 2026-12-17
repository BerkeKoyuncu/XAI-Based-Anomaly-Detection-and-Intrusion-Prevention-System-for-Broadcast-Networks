import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import dpkt

from src.anomaly.lifecycle import evaluate, train
from src.anomaly.registry import ModelManager
from src.common.io import read, save
from src.data.dataset import Dataset, prepare
from src.data.demo import create_demo
from src.data.windows import decode, generate


class IntegrationTests(unittest.TestCase):
    def test_registry_switch(self):
        # Separate temporary fixture for the accepted version and rollback paths.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            create_demo(root / "fixture")
            plan = read(root / "fixture/manifest.json")
            plan["synthetic"] = False
            save(root / "roles.json", plan)
            prepare(root / "fixture/csv", root / "roles.json", root / "prepared")
            data = Dataset(root / "prepared")
            save(root / "tiny.json", read(Path("configs/baseline.json")) | {"epochs": 1})
            manager = ModelManager(root)
            for version in ("v1", "v2"):
                train(data, root / "tiny.json", root, version)
                evaluate(data, root / version, "validation")
                with self.assertRaises(ValueError):
                    manager.activate_validated(version, 0, 1, "strict test")
                manager.activate_validated(version, 1, 0, "unit test")
                self.assertEqual(manager.get_active().version, version)
            manager.rollback()
            self.assertEqual(manager.get_active().version, "v1")

    def test_dhcp(self):
        dhcp = dpkt.dhcp.DHCP(opts=[(53, b"\x01")])
        udp = dpkt.udp.UDP(sport=68, dport=67, data=bytes(dhcp))
        udp.ulen = len(udp)
        ip = dpkt.ip.IP(p=17, data=udp)
        frame = dpkt.ethernet.Ethernet(dst=b"\xff" * 6, src=b"A" * 6, type=2048, data=ip)
        self.assertEqual(decode(bytes(frame))[-1], "discover")
        w = list(generate([(100, bytes(frame)), (102, bytes(frame))], "demo", 2, 60, uuid4()))[
            0
        ]
        self.assertEqual(w.values[w.names.index("dhcp_discover_per_s")], 0.5)
        self.assertEqual(len(w.names), 20)
