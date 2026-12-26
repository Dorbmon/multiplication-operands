"""Make the short reading edition from the full pdfLaTeX build.

The appendix index uses the full paper's numbering. Links from the
article point to the corresponding index entry or the reproduced figure.
"""
from pathlib import Path
import argparse
import os
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def body(full):
    source = (ROOT/"main.tex").read_text().split(r"\appendix")[0]
    guide = (ROOT/"guide.tex").read_text()
    labels = {}
    rx = re.compile(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{(\d+)\}")
    for name, no, page in rx.findall((full/"main.aux").read_text()):
        labels[name] = (no, int(page))
    keys = re.findall(r"\\experimentlink\{([^}]+)\}", guide)
    assert len(keys) == len(set(keys))
    for name in ("fig:cuts", "fig:relay", "fig:series", "fig:units"):
        keys.append(name)
    pointers = []
    for name in keys:
        n, p = labels[name]
        pointers.append(r"\newlabel{"+name+"}{{"+n+"}{"+str(p)+"}{}{pointer."+name+"}{}}")
    source = source.replace(r"\begin{document}", "\n".join(pointers)+"\n"+r"\begin{document}")
    guide = guide[:guide.index(r"\section*")] + r"""\ifdefined\linenumbersep\setlength{\linenumbersep}{1.1cm}\fi
\section*{Index to the full paper}
Use these section and page numbers in the
full paper. The default model is Qwen2.5-0.5B.
\newcommand{\experimentlink}[2]{\par\noindent\hypertarget{pointer.#1}{}\makebox[2.9em][l]{\ref*{#1}}#2\nobreak\dotfill\pageref*{#1}\par}
\begingroup
\small\raggedright
""" + guide[guide.index(r"\subsection*"):]
    return source+guide+"\n"+(ROOT/"scripts"/"reader_tail.tex").read_text()+"\n"+r"\end{document}"+"\n"


def build(full, output):
    with tempfile.TemporaryDirectory(prefix="reading-") as t:
        work = Path(t)
        main = work/"reader.tex"
        main.write_text(body(full))
        shutil.copyfile(full/"main.bbl", work/"reader.bbl")
        for _ in range(3):
            p = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                                "-output-directory="+t, str(main)], cwd=ROOT,
                               env=dict(os.environ, TEXINPUTS=t+os.pathsep+os.environ.get("TEXINPUTS", "")),
                               capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(p.stdout[-1800:])
        log = (work/"reader.log").read_text()
        issues = [l for l in log.splitlines() if any(s in l for s in
                 ("Warning:", "Overfull", "undefined references", "undefined citations", "pdfTeX warning"))]
        if issues:
            raise RuntimeError("\n".join(issues[:20]))
        if shutil.which("pdfinfo"):
            check_links(work/"reader.pdf")
        shutil.copyfile(work/"reader.pdf", output)
        print(next(line for line in log.splitlines() if "Output written" in line))


def check_links(pdf):
    """Keep each reading-edition pointer on its designated index page."""
    raw=subprocess.check_output(["pdfinfo","-dests",str(pdf)],text=True)
    observed={k:int(p) for p,k in re.findall(r'^\s*(\d+)\s+\[[^\n]+?\]\s+"pointer\.([^"]+)"',raw,re.M)}
    pages=(ROOT/"guide.tex").read_text().split(r"\clearpage")
    first=min(v for k,v in observed.items() if not k.startswith("fig:"))
    for page,body in enumerate(pages,first):
        for key in re.findall(r"\\experimentlink\{([^}]+)\}",body):
            assert observed.get(key)==page,(key,page,observed.get(key))
    assert all(observed.get("fig:"+k,0)>first+1 for k in ("cuts","relay","series","units"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", default=ROOT, type=Path,
                    help="Folder with main.aux and main.bbl from the complete manuscript")
    ap.add_argument("-o", "--output", default=ROOT/"reader.pdf", type=Path)
    args = ap.parse_args()
    build(args.full.resolve(), args.output.resolve())
