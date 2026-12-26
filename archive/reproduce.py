"""Recreate the paper's numerical exhibits from the archived observations.

Without arguments, verify the archive and regenerate everything in a scratch
directory. The original files remain untouched. GPU inference is separate.
"""
import argparse
import difflib
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent
INDEX='reproducibility/observations.sha256'
PROGRAMS={
  'original':('scripts/results.py','extension/report.py'),
  'circuit':('circuit/measure.py','circuit/figures.py','circuit/competition_report.py',
             'circuit/source_report.py','circuit/sender_report.py','circuit/token_report.py',
             'circuit/partition_report.py','circuit/access_report.py','circuit/conflict_report.py',
             'circuit/before_report.py'),
  'aligned':('aligned/analyze.py',),
  'decomposition':('decomposition/summarize.py',),
  'links':('links/measure.py','links/figure.py'),
  'calculator':('calculator/measure.py',),
  'decoder':('decoder/report.py','decoder/mediator.py','decoder/intact_report.py','decoder/nonlinear_report.py',
             'decoder/follow_report.py','decoder/ranges_report.py','decoder/upper_report.py','decoder/full_report.py',
             'decoder/chain_report.py','decoder/choice_report.py','decoder/cutset_report.py','decoder/stability_report.py',
             'decoder/eight_report.py','decoder/agreement_report.py','decoder/neutral_report.py','decoder/common_report.py',
             'decoder/redirect_report.py','decoder/factorizations_report.py','decoder/witnesses_report.py',
             'decoder/balance_report.py','decoder/digit_space_report.py','decoder/after_m20_report.py',
             'decoder/trace_report.py','decoder/order_report.py','decoder/envelope_report.py'),
  'geometry':('geometry/measure.py',),
  'routing':('routing/measure.py',),
  'residue':('residue/analyze.py',),
  'dial':('dial/measure.py',),
  'coordinate':('coordinate/measure.py',),
  'sparse':('sparse/measure.py','sparse/fit_report.py'),
  'stopping':('stopping/measure.py',),
  'factor_split':('factor_split/measure.py',),
  'whole':('whole/measure.py','whole/holdout.py','whole/mix_report.py','whole/width_report.py',
           'whole/role_report.py','whole/same_width_report.py'),
  'term_swap':('term_swap/measure.py',),
  'expert':('expert/measure.py','expert/path_report.py','expert/rec_report.py','expert/lag_report.py','expert/disentangle_report.py','expert/joint_report.py','expert/mixed_report.py','expert/tail_report.py','expert/natural_report.py','expert/second_report.py','expert/overlap_report.py','expert/columns_report.py','expert/query_report.py','expert/reset_report.py','expert/history_report.py','expert/signals_report.py'),
  'separate':('separate/measure.py',),
  'isolated':('isolated/measure.py','isolated/merge_report.py'),
  'digit_rule':('digit_rule/measure.py','digit_rule/edit_report.py','digit_rule/transport_report.py','digit_rule/algebra.py',
                'digit_rule/native_report.py','digit_rule/cut_report.py','digit_rule/calibrate_report.py'),
  'compact':('compact/report.py','compact/suffix_report.py','compact/inside_report.py','compact/path_figure.py','compact/late_report.py'),
  'recent':('recent/report.py','recent/stability.py','recent/units_report.py','recent/entry_report.py',
            'recent/channel_report.py','recent/channel_fit_report.py','recent/channel_splits_report.py'),
  'generalization':('recent/stability.py','generalization/measure.py','generalization/notation_report.py',
                    'generalization/steps_report.py','generalization/across_report.py',
                    'generalization/two_reads_report.py',
                    'generalization/identity_report.py','generalization/key_report.py','generalization/factor_report.py','generalization/subtotal_report.py','generalization/cuts_report.py',
                    'generalization/channels_report.py','generalization/arrival_report.py','generalization/operation_report.py',
                    'generalization/operator_report.py','generalization/compatibility_report.py',
                    'generalization/dot_report.py','generalization/recur_report.py','generalization/chat_report.py','generalization/newline_report.py',
                    'generalization/bridge_report.py','generalization/level_report.py','generalization/axes_report.py',
                    'generalization/cross_words_report.py','generalization/baseline_report.py','generalization/baseline_text_report.py'),
  'explorer':('explorer/build.py',),
}

def observations():
    files=sorted(p.relative_to(ROOT) for pattern in
                 ('data/*','*/data/*','extension/*.json','generalization/token_checks.json','recent/q4_manifest.json',
                  'whole/GRANITE.md','whole/*.sha256','recent/OUTPUTS.md',
                  'geometry/PREDICTIONS.md','geometry/PREDICTIONS.sha256')
                 for p in ROOT.glob(pattern)if p.is_file())
    assert len(files)==len(set(files))
    return files

def inventory():
    return ''.join(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()+'  '+p.as_posix()+'\n'
                   for p in observations())

def compare(a,b,which):
    if a!=b:
        diff=''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),
                fromfile='archived/'+which,tofile='rebuilt/'+which,n=1))
        raise ValueError('Difference in '+which+'\n'+diff[:1800])

def verify_inventory():
    compare((ROOT/INDEX).read_text(),inventory(),INDEX)
    print(f'Checked SHA-256 for {len(observations())} data files.',flush=True)

def stage(destination):
    # Never seed with a generated table, summary or plot.
    sources=list(ROOT.glob('*/*.py'))+[ROOT/'explorer/template.html']
    for rel in [p.relative_to(ROOT)for p in sources]+observations():
        p=destination/rel
        p.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/rel,p)
    for k in ('tables','figures'):
        (destination/k).mkdir(exist_ok=True)

def run(destination,parts,verbose=False):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',
             PYTHONDONTWRITEBYTECODE='1',NUMEXPR_NUM_THREADS='1')
    env.pop('PYTHONOPTIMIZE',None)
    env.pop('PYTHONPATH',None)
    finished=set()
    for key in parts:
        for file in PROGRAMS[key]:
            # Some reports also supply inputs to another analysis group.
            if file in finished:continue
            start=time.monotonic()
            r=subprocess.run([sys.executable,file],cwd=destination,env=env,
                             capture_output=True,text=True)
            if verbose or r.returncode:
                print(r.stdout,flush=True)
            if r.stderr:print(r.stderr,file=sys.stderr,flush=True)
            r.check_returncode()
            finished.add(file)
            print(f'OK {file} ({time.monotonic()-start:.1f}s)',flush=True)

def products(directory):
    return sorted(p.relative_to(directory)for pattern in ('tables/*.tex','figures/*.pdf','explorer/evidence.html','digit_rule/*_rule.json.gz')
                  for p in directory.glob(pattern))

def summaries(directory):
    raw = set(observations())
    return sorted(p.relative_to(directory) for p in directory.glob("*/*.json")
                  if p.relative_to(directory) not in raw)


def compare_json(a, b, location):
    """Require the same records, integer counts, and numerical summaries."""
    if a == b:
        return
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for name in a:
            compare_json(a[name], b[name], location+"/"+name)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for j, (x, y) in enumerate(zip(a, b)):
            compare_json(x, y, location+"/"+str(j))
    elif isinstance(a, float) and isinstance(b, float):
        # Float32 vector reductions depend on the BLAS implementation.
        norms = "expert/results.json/interaction/rectangle/norms/"
        tolerance = 3e-6 if location.startswith(norms) else 1e-8
        absolute = 1e-10
        if "_rule.json.gz/" in location:
            tolerance, absolute = 0, 1e-13
        if math.isclose(a, b, rel_tol=tolerance, abs_tol=absolute):
            return
        raise ValueError(f"Different summary at {location}: {a} vs {b}")
    else:
        raise ValueError(f'Different summary at {location}: {str(a)[:96]} vs {str(b)[:96]}')


def verify_output(destination,all_steps):
    out=products(destination)
    summaries_out=summaries(destination)
    if all_steps:
        compare('\n'.join(map(str,summaries(ROOT))), '\n'.join(map(str,summaries_out)), 'summaries')
    for rel in summaries_out:
        compare_json(json.loads((ROOT/rel).read_bytes()),
                     json.loads((destination/rel).read_bytes()),str(rel))
    print(f'Checked {len(summaries_out)} JSON summaries.',flush=True)
    if all_steps:
        compare('\n'.join(map(str,products(ROOT))), '\n'.join(map(str,out)), 'exhibits')
    for rel in out:
        if rel.suffix=='.pdf':
            assert (destination/rel).read_bytes().startswith(b'%PDF-')
        elif rel.as_posix() == "tables/dial_fits.tex":
            def normalize_zero(path):
                return re.sub(r"(?<= & )-0[.]000(?= )", "0.000", path.read_text())
            compare(normalize_zero(ROOT / rel), normalize_zero(destination / rel), str(rel))
        elif rel.as_posix() == "tables/factors_checks.tex":
            # Only the final column reports floating-point reconstruction
            # error. All discrete checks and the row layout must match.
            pattern = r"(?<= & )[0-9.]+e-\d+(?= \\\\$)"
            def separate_errors(path):
                data = path.read_text()
                values = re.findall(pattern, data, re.MULTILINE)
                assert len(values) == 2
                return re.sub(pattern, "", data, flags=re.MULTILINE), values
            archived, a = separate_errors(ROOT / rel)
            rebuilt, b = separate_errors(destination / rel)
            compare(archived, rebuilt, str(rel))
            for x, y in zip(a, b):
                if abs(float(x) - float(y)) > 1e-10:
                    raise ValueError(f"Gram reconstruction error changed from {x} to {y}")
            print(f"Gram reconstruction errors: archived {a}, rebuilt {b}", flush=True)
        elif rel.suffix=='.gz':
            import gzip
            from digit_rule.predict import predict
            old, new = [json.loads(gzip.decompress((base/rel).read_bytes()))
                        for base in (ROOT, destination)]
            compare_json(old, new, str(rel))
            for n in range(10, 100):
                for b in range(1, 10):
                    for k in (0, 32, 128):
                        if predict(old, n, b, k) != predict(new, n, b, k):
                            raise ValueError(f"Different prediction for {n} * {b} with {k} channels in {rel}")
        else:
            compare((ROOT/rel).read_text(),(destination/rel).read_text(),str(rel))
    print(f'Checked {len(out)} exhibits. TeX and HTML match exactly except for signed zeros in dial fits and Gram errors (absolute tolerance 1e-10). '
          'Plots must be regenerated as PDFs.',flush=True)

def main():
    if not __debug__:raise SystemExit('Use normal Python with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',nargs='+',choices=list(PROGRAMS),help='Run only these analyses.')
    p.add_argument('--write',action='store_true',help='Regenerate files in this project instead of comparing in a temporary directory.')
    p.add_argument('--new-observations',action='store_true',
                   help='In a new inference run only, accept locally generated observations with --write.')
    p.add_argument('--verbose',action='store_true')
    args=p.parse_args()
    if args.new_observations and not args.write:p.error('--new-observations requires --write')
    if not args.new_observations:verify_inventory()
    if args.write:
        for path in ('tables','figures'):(ROOT/path).mkdir(exist_ok=True)
        run(ROOT,args.only or PROGRAMS,args.verbose)
    else:
        with tempfile.TemporaryDirectory(prefix='multiplication-')as scratch:
            d=Path(scratch)
            stage(d)
            run(d,args.only or PROGRAMS,args.verbose)
            verify_output(d,args.only is None)

if __name__=='__main__':main()
