"""Tek kaydı değerlendir ve açıkla.

python -m src.explain.show MODEL_KLASORU PENCERE.json --reference runs/xai/MODEL/reference.npz
"""

import argparse
from pathlib import Path

from ..anomaly.model import load_bundle
from ..anomaly.service import DetectionService
from ..common.contracts import FeatureWindow
from ..common.io import read
from .labels import label
from .reference import load
from .service import ExplanationService
from .text import number, summary


def main():
    p = argparse.ArgumentParser(description="Tek kaydı açıkla")
    p.add_argument("model", type=Path)
    p.add_argument("window", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    a = p.parse_args()
    try:
        bundle = load_bundle(a.model)
        window = FeatureWindow(**read(a.window))
        result = DetectionService(bundle).evaluate(window)
        e = ExplanationService(bundle, load(a.reference, bundle)).explain(window, result)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Hata: {exc}") from exc
    print(f"Karar: {result.status} | puan {result.anomaly_score} | eşik {result.threshold}")
    print(summary(e))
    for f in e.features:
        name = label(f.name)[0]
        print(f"  {name:38s} değer {number(f.value):>14s}   katkı {f.phi:+.4f}   sapma {f.deviation:+.1f} ss")


if __name__ == "__main__":
    main()
