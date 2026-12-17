"""Small reproducible fixtures. Neither generated traffic nor metrics represent BCCC."""

import csv
from pathlib import Path

import numpy as np

from ..common.io import save
from ..common.schema import FLOW
from .dataset import prepare


def create_demo(folder: Path):
    raw = folder / "csv"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(42)
    files = []
    for role, n in [
        ("train", 4096),
        ("calibration", 1200),
        ("validation", 900),
        ("test", 1200),
    ]:
        path = raw / f"{role}.csv"
        trusted = role in ("train", "calibration")
        files.append(dict(path=path.name, session=role, role=role, trusted_normal=trusted))
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([*FLOW.names, "label"])
            for i in range(n):
                label = "Benign"
                arp, dhcp = rng.poisson([1.8, 0.5])
                if not trusted and i % 5 == 0:
                    label = "synthetic_arp" if i % 10 == 0 else "synthetic_dhcp"
                    if label == "synthetic_arp":
                        arp += rng.poisson(6)
                    else:
                        dhcp += rng.poisson(4)
                req = rng.binomial(arp, 0.6)
                protocols = rng.poisson([0.5, 0.2, 0.7, 0.1])
                count = arp + dhcp + sum(protocols) + rng.poisson(18) + 1
                dt = rng.uniform(0.15, 2.5)
                sizes = rng.integers(64, 1500, count)
                writer.writerow(
                    [
                        dt,
                        count,
                        sizes.sum(),
                        sizes.sum() / dt,
                        sizes.mean(),
                        sizes.max(),
                        sizes.min(),
                        sizes.std(),
                        arp,
                        req,
                        arp - req,
                        rng.binomial(arp, 0.05),
                        dhcp,
                        *protocols,
                        1 + int(arp > 0) + int(dhcp > 0) + np.count_nonzero(protocols),
                        label,
                    ]
                )
    save(
        folder / "manifest.json",
        dict(
            schema_version=FLOW.version,
            normal_label="Benign",
            attack_labels=["synthetic_arp", "synthetic_dhcp"],
            files=files,
            synthetic=True,
        ),
    )
    prepare(raw, folder / "manifest.json", folder / "dataset")
