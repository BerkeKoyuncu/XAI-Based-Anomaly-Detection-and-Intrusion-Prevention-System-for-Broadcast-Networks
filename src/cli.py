import argparse
import json
from pathlib import Path

from .anomaly.lifecycle import compare, evaluate, train, version_path
from .anomaly.registry import ModelManager
from .anomaly.service import DetectionService
from .common.contracts import AnalysisRecord, FeatureWindow
from .common.io import JsonlSink, read, save
from .common.schema import FLOW
from .data.dataset import Dataset, inspect_data, prepare
from .data.demo import create_demo


def demo(root):
    folder = root / "demo"
    create_demo(folder)
    ds = Dataset(folder / "dataset")
    for name in ("baseline", "log1p"):
        version = "demo-" + name
        train(ds, Path(f"configs/{name}.json"), root, version)
        evaluate(ds, root / version, "validation")
    scores = compare([root / "demo-baseline", root / "demo-log1p"])
    save(folder / "comparison.json", scores)
    return scores


def main():
    parser = argparse.ArgumentParser(description="Çevrim dışı model geliştirme")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    windows = sub.add_parser("windows")
    windows.add_argument("capture", type=Path)
    windows.add_argument("out", type=Path)
    windows.add_argument("--seconds", type=int, default=2)
    windows.add_argument("--history", type=int, default=60)
    ins = sub.add_parser("inspect")
    ins.add_argument("source", type=Path)
    ins.add_argument("manifest", type=Path)
    ins.add_argument("--labels", action="store_true")
    ins.add_argument("--schema", default=FLOW.version)
    prep = sub.add_parser("prepare")
    for key in ("source", "manifest", "out"):
        prep.add_argument(key, type=Path)
    for name in ("train", "evaluate", "predict", "activate"):
        p = sub.add_parser(name)
        p.add_argument("version")
        if name in ("train", "evaluate"):
            p.add_argument("dataset", type=Path)
        if name == "train":
            p.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
        if name == "evaluate":
            p.add_argument("--split", choices=["validation", "test"], default="validation")
        if name == "predict":
            p.add_argument("window", type=Path)
        if name == "activate":
            p.add_argument("--max-fpr", required=True, type=float)
            p.add_argument("--min-recall", required=True, type=float)
            p.add_argument("--reason", required=True)
    sub.add_parser("compare").add_argument("versions", nargs="+")
    sub.add_parser("rollback")
    args = parser.parse_args()
    root = args.runs
    manager = ModelManager(root)
    match args.cmd:
        case "demo":
            return demo(root)
        case "windows":
            from .data.windows import extract

            return extract(args.capture, args.out, args.seconds, args.history)
        case "inspect":
            inspect_data(args.source, args.manifest, args.schema, args.labels)
        case "prepare":
            return prepare(args.source, args.manifest, args.out)
        case "train":
            b = train(Dataset(args.dataset), args.config, root, args.version)
            return {"version": b.version, "threshold": b.threshold}
        case "evaluate":
            return evaluate(
                Dataset(args.dataset), version_path(root, args.version), args.split
            )["summary"]
        case "compare":
            return compare([version_path(root, v) for v in args.versions])
        case "predict":
            window = FeatureWindow(**read(args.window))
            try:
                bundle = manager.get_by_version(args.version)
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, EOFError):
                bundle = None
            result = DetectionService(bundle).evaluate(window)
            JsonlSink(root / "analysis.jsonl").append(
                AnalysisRecord(window=window, result=result)
            )
            return result.model_dump(mode="json")
        case "activate":
            manager.activate_validated(args.version, args.max_fpr, args.min_recall, args.reason)
            return manager.history()[-1]
        case "rollback":
            manager.rollback()
            return manager.history()[-1]


def run():
    try:
        output = main()
        if output is not None:
            print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, KeyError, OSError, RuntimeError) as e:
        raise SystemExit(f"Hata: {e}") from e
