"""Package only the standalone calculations and their source notices."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

BASE = Path(__file__).resolve().parents[1]


def files(whole=False):
    if whole:
        for rel in ("README.md", "decode.py", "verify.py", "data/decoder_original.npz",
                    "data/decoder_new.npz", "PLAN.md", "SCALAR.md", "nonlinear.py",
                    "data/derivatives.npz", "NONLINEAR.md", "UPPER_CPU.md", "upper_cpu.py",
                    "data/constants_original.npz", "data/constants_new.npz", "FROM_WEIGHTS.md",
                    "from_weights.py", "check_weights.py", "chain.py", "CHAIN.md", "SELECTION.md",
                    "cutset.py", "settings.py", "replay_cutset.py", "CUTSET.md", "SELECTION_STABILITY.md",
                    "data/cutset_dev.json.gz", "share.py", "common_plan.py", "COMMON.md"):
            yield BASE/"decoder"/rel, rel
        for rel in ("README.md", "Qwen2.5-0.5B.txt", "Qwen3.5-0.8B.txt"):
            yield BASE/"licenses"/rel, "licenses/"+rel
        return
    for rel in ("README.md", "trace.py", "verify.py"):
        yield BASE/"portable"/rel, rel
    for rel in ("digit_rule/predict.py", "compact/program.py", "compact/late.py"):
        yield BASE/rel, rel
    for key in ("q25", "q35s"):
        name = f"digit_rule/{key}_rule.json.gz"
        yield BASE/name, name
        for prefix in ("", "late_"):
            for p in ("original", "fresh"):
                for b in ("small", "large"):
                    name = f"compact/data/{prefix}{key}_{p}_{b}.npz"
                    yield BASE/name, name
    for p in sorted((BASE/"licenses").iterdir()):
        if p.is_file():
            yield p, "licenses/"+p.name


def build(path, whole=False):
    root = 'whole-decoder/' if whole else 'digit-circuits/'
    manifest = []
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        for p, name in files(whole):
            z.write(p, root+name)
            manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+name)
        z.writestr(root+"SHA256SUMS", "\n".join(manifest)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new ZIP path")
    parser.add_argument("--whole", action="store_true", help="Bundle the free decoder")
    args = parser.parse_args()
    build(args.output, args.whole)
