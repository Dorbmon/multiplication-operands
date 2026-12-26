"""Bundle TeX files, a small numerical audit or a verified research archive. Never overwrites an existing ZIP."""
import argparse
import hashlib
from io import BytesIO
import os
from pathlib import Path
import posixpath
import re
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import reproduce


def manuscript():
    outputs = {f: f for f in [
        "acl.sty", "acl_natbib.bst", "references.bib", "scripts/make_reader.py",
        "scripts/reader_tail.tex",
    ]}
    outputs["README.md"] = "reproducibility/TEX.md"
    for pat in ("*.tex", "tables/*.tex", "figures/*.pdf"):
        for path in ROOT.glob(pat):
            name = path.relative_to(ROOT).as_posix()
            outputs[name] = name
    main = (ROOT/"main.tex").read_text()
    assert all(item in main for item in (r"\bibliography{references}", r"\appendix"))
    for name in outputs:
        if not name.endswith(".tex"):
            continue
        source = (ROOT/name).read_text()
        for item in re.findall(r"\\input\{([^{}]+)\}", source):
            assert item+".tex" in outputs, (name, item)
        for item in re.findall(r"\\inputrows\s+([^\s]+\.tex)|\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", source):
            dep = "".join(item)
            assert dep in outputs, (name, dep)
        # Some families of tables pass a generated path through a TeX macro.
        for dep in re.findall(r"\{(tables/[A-Za-z0-9_]+\.tex)\}",source):
            assert dep in outputs,(name,dep)
    return outputs


def research():
    reproduce.verify_inventory()
    outputs = {p.as_posix(): p.as_posix() for p in reproduce.observations()}
    outputs.update(manuscript())
    for f in ("README.md", "main.pdf", "reader.pdf", "reproduce.py",
              "infer.py", reproduce.INDEX, "explorer/evidence.html", "explorer/template.html"):
        outputs[f] = f
    for pat in ("*/*.py", "*/*.md", "*/*.json", "circuit/replay.sh", "reproducibility/*.txt",
                "licenses/*.txt", "digit_rule/*_rule.json.gz"):
        for p in ROOT.glob(pat):
            k = p.relative_to(ROOT).as_posix()
            if any(f.startswith(".") for f in Path(k).parts):
                continue
            outputs[k] = k
    assert all(k == v for k, v in outputs.items())
    for rel in reproduce.products(ROOT):
        assert rel.as_posix() in outputs, rel
    return outputs


def core_audit():
    from audit import core, products, reads, writes, history
    core.compare_rows(core.collect())
    reads.check()
    products.check()
    writes.check()
    history.check()
    outputs = {p:p for p in (*core.FILES,*reads.FILES,*products.FILES,*writes.FILES,*history.FILES)}
    for tag in (*core.TABLES,*reads.TABLES,*products.TABLES,*writes.TABLES,*history.TABLES):
        p = f"tables/{tag}.tex"
        outputs[p] = p
    outputs["audit/core.py"] = "audit/core.py"
    outputs["audit/reads.py"] = "audit/reads.py"
    outputs["audit/products.py"] = "audit/products.py"
    outputs["audit/writes.py"] = "audit/writes.py"
    outputs["audit/history.py"] = "audit/history.py"
    outputs["README.md"] = "audit/README.md"
    return outputs


def member(name, data, archive):
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
    info.compress_type = ZIP_STORED if name.endswith((".gz", ".npz")) else ZIP_DEFLATED
    archive.writestr(info, data)


def check_links(files):
    """Resolve relative Markdown links in the archive's own directory layout."""
    for name, file in files.items():
        if not name.endswith(".md"):
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)", (ROOT/file).read_text()):
            if ":" in target or target.startswith("#"):
                continue
            rel = posixpath.normpath(posixpath.join(posixpath.dirname(name), target.split("#")[0]))
            if rel not in files and not any(x.startswith(rel + "/") for x in files):
                raise FileNotFoundError(f"Link from {name} to {target} is missing from the ZIP")


def build(path, include_observations, small_audit=False):
    if path.exists():
        raise FileExistsError(path)
    data = core_audit() if small_audit else (research() if include_observations else manuscript())
    for file in data.values():
        x = ROOT/file
        if not x.is_file() or x.is_symlink() or ROOT not in x.resolve().parents:
            raise FileNotFoundError(file)
        if file.startswith("tables/") and not x.read_bytes().strip():
            raise ValueError(f"Empty table {file}")
    check_links(data)
    checks = {}
    with tempfile.TemporaryDirectory(prefix=".package-", dir=path.parent) as tmp:
        out = Path(tmp)/"archive.zip"
        with ZipFile(out, "x") as archive:
            for name, file in sorted(data.items()):
                raw = (ROOT/file).read_bytes()
                if small_audit and file.endswith(".json.gz"):
                    from audit import history
                    if file in history.FILES:
                        raw=history.trim(file,raw)
                if small_audit and file.endswith(".npz"):
                    from audit import writes
                    assert file in writes.FILES
                    clean=BytesIO()
                    with ZipFile(BytesIO(raw)) as src, ZipFile(clean,"w") as target:
                        for key in writes.keep(file):
                            member(key,src.read(key),target)
                    raw=clean.getvalue()
                checks[name] = hashlib.sha256(raw).hexdigest()
                member(name, raw, archive)
            manifest = "".join(d+"  "+k+"\n" for k, d in checks.items()).encode()
            member("SHA256SUMS", manifest, archive)
        with ZipFile(out, "r") as archive:
            assert len(archive.namelist()) == len(checks)+1
            assert archive.read("SHA256SUMS") == manifest
            for name, expected in checks.items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected, name
        os.link(out, path)
    print(path, len(checks), "files and manifest,", path.stat().st_size, "bytes")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new ZIP path")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit", action="store_true", help="Recount selected contributions with the standard library")
    modes.add_argument("--research", action="store_true", help="Include the observations and code as well as TeX")
    args = parser.parse_args()
    build(args.output.absolute(), args.research, args.audit)
