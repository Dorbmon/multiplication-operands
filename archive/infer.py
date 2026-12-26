"""Print or execute the GPU protocol in a separate directory. Default is a dry run."""
from dataclasses import dataclass
from pathlib import Path
import argparse, hashlib, json, os, shlex, shutil, subprocess, sys, time
import reproduce

ROOT=Path(__file__).resolve().parent

@dataclass(frozen=True)
class Job:
    section:str
    directory:str
    arguments:tuple
    generation:int
    environment:dict
    def show(self):
        env=' '.join(f'{k}={v}'for k,v in self.environment.items())
        cmd=f'"$PY{self.generation}" '+shlex.join(self.arguments)
        return '(cd '+self.directory+' && '+(env+' ' if env else '')+cmd+')'

def protocol():
    jobs=[]
    reference = os.environ.get("Q35B_REFERENCE")
    if reference not in (None, "", "1"):
        raise ValueError("Set Q35B_REFERENCE=1 for reference runs or leave it unset.")
    def add(section,directory,version,*scripts,**env):
        for script in scripts:
            entry,*args=script.split()
            assert (ROOT/directory/(entry+'.py')).is_file(),(directory,entry)
            # Include the optional reference computation in commands.txt and
            # in the resume signature, including cross-checkpoint jobs.
            options = dict(env)
            if reference and "q35b" in args:
                options["Q35B_REFERENCE"] = "1"
            jobs.append(Job(section,directory,(entry+'.py',*args),version,options))
    def old(section,*scripts):
        add(section,section,4,*scripts)
    # The earlier, twenty-case chat panel is supplied as observations.
    old('extension','study 0 mul','study 1 mul','study 2 mul','study 0 long','study 0 add',
         'chat gemma4','chat qwen4','chat gemma4 scan','trace','confirm','natural')
    old('circuit','boundary','grid','paths dev','paths test','screen layers','screen 22',
         'refinement','channels','crossed','alternatives','circuit_test dev','circuit_test test',
         'stress','graph search','graph test','graph new','temporal test','temporal new',
         'controls','specificity','detached','decoder','units','consistency','readout','precision',
         'competition 20','sources 16','senders 16','token_sources 16 10','partition 90 5','access 90 5',
         'conflict 42 20','before 36 9')
    old('aligned','run')
    old('decomposition','exchange','sensitivity','completion')
    old('links','gain','headspace','relay','terms','bounded original new','scalar_path original new',
          'early','first original new fp32','input','offset','width','roles',
          *[f'factor {t} {k}' for t in ('2','3','mixed','native')for k in ('mul','add','sub')
            if not (t=='3'and k=='sub')])
    old('calculator','evaluate 200 dev test','compact 200','later 200','backward 200 search original new')
    old("decoder", "capture original new", "build", "linearize", "follow original 6", "follow new 6", "intact 16 original", "intact 16 new", "finish original new")
    old("decoder", "ranges original 10", "ranges new 10")
    add("decoder","decoder",4,"replay_upper","check_weights --write","replay_full",
        "replay_chain original new","choose","replay_choice original new","replay_cutset dev original new",
        "selection_stability","eight dev original new","neutral original new",
        "agreement dev","agreement original","agreement new","common_check","common original new","redirect original new",
        "factorizations_cpu","factorizations original new","witnesses original new","balance original new",
        "digit_space original new","after_m20 original new","trace_scalar original new","order original new",
        "envelope original new","lastpaths original new",
        OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    old('dial','run 6','remainder 12')
    old('residue','fixed','exchange','exchange --hybrid','sweep','mixed')
    old('routing','query 75','operator_trace 20 14','relay 16 14','head 20 16','cross 17 8','switch 21 8')
    old('coordinate','intervene','receiver','bits','depth','mix','short','relay_channels','history','query','template')
    old('sparse','rank','replay 240 dev original alternate','fit','swap',
              'fit_replay fit 240 dev original alternate','fit_replay swap 240 dev original alternate')
    old('stopping','run','sets','free')
    old('factor_split','optimize','replay','time_controls','time_replay')
    for k in ['q25','q35s']:
        add('term_swap','term_swap',4 if k=='q25'else 5,
            f'train {k}',f'greedy {k}',f'balanced {k}')
    # Free, paired, combine, class means, route, answer cache survey,
    # cache generation, first block, and entrance batches.
    core={
       'q25': (10,10,10,10,32,52,12,20,20),
       'q35s':(10,10,10,10,32,26,6,6,7),
       'q35m':(10,10,10,10,20,20,3,12,10),
       'q35b':(8,10,10,8,18,24,7,12,10),
       'g4':  (12,12,10,10,16,20,8,12,10),
       'q4':  (10,10,10,10,16,16,8,12,10),
    }
    # Ordinary inputs, interaction, exchange, mixed terms, free replay,
    # constant input, two multipliers, left digits and internal trace.
    dense={
      'q25':(90,20,64,24,10,32,8,18,6),
      'q35s':(90,16,48,10,6,20,3,7,2),
      'q35m':(45,8,32,8,8,16,2,5,2),
      'q35b':(30,5,24,5,7,12,3,7,4),
    }
    resident={'q35b':32,'g4':4,'q4':0}
    for key,(f,p,b,c,r,t,g,e,o)in core.items():
        def issue(*scripts,**env):
            if key in resident:
                env.setdefault('RESIDENT_LAYERS',str(resident[key]))
            add(key,'recent',5,*scripts,**env)
        if key=='g4':issue('verify_gemma')
        elif key=='q4':
            issue('verify_weights','fixed_groups','verify_qwen4')
            issue('verify_qwen4','control',Q4_VENDOR='1')
        issue(f'followup {key} dev heads test',f'free {key} {f}',f'cross {key} 40',
              f'paired {key} {p}',f'combine {key} {b}',f'factor_codes {key} {c}',
              f'routes {key} {r}',f'cache_trace {key} {t} dev heads test',
              f'cache_free {key} {g}',f'initial {key} {e}',f'entrance {key} {o}')
        dose={'q25':12,'q35s':7,'q35m':4,'q35b':7,'g4':8,'q4':4}[key]
        issue(f'units {key} {dose}',**({'RESIDENT_LAYERS':'2'} if key=='g4' else {}))
        if key=='q4':
            issue('groups dev 18 64','groups test 6','experts opposed 10','experts free 6',
                  'consensus 24','individual 3')
            issue('free q4 10',Q4_VENDOR='1')
        if key not in dense:continue
        entry_batch={"q25":10, "q35s":5, "q35m":3, "q35b":3}[key]
        issue(f'entry {key} {entry_batch}')
        if key=='q25':issue('channel_routes q25 32 6','channel_fit q25 18','channel_test q25 32 6',
                            'channel_splits 24 5')
        if key=='q35s':issue('channel_routes q35s 8 4','channel_fit q35s 12','channel_test q35s 8 4')
        a,i,x,c,f,u,v,l,h=dense[key]
        modes='natural'
        issue(f'natural {key} {a}',f'interactions {key} {i}',f'bilinear {key} {i}',
              f'exchange_terms {key} {x}')
        if key in ('q35m','q35b'):
            issue(f'repeat {key} {10 if key=="q35m" else 8} original extra')
            modes+=' repeat'
        else:issue(f'transport {key}')
        issue(f'causal_products {key} {c} {modes}',f'product_free {key} {f} {modes}',
              f'fixed_input {key} {u}',f'divide {key} {v} dev test',
              f'left {key} {l}',f'inside {key} {h}')
        if key=='q25':continue
        ri,ra,ta,tn,form={'q35s':(2,2,7,5,5),'q35m':(4,4,10,6,4),'q35b':(4,4,8,5,4)}[key]
        issue(f'routes_inside {key} {ri}',f'routes_answer {key} {ra}',
              f'tap {key} {ta}',f'tap_natural {key} {tn}',f'formula {key} {form}')
        if key=='q35s':
            issue('attribution q35s 6 6','attribution_answer q35s 7','unseen 6 3',
                  'unseen_answer 3 value','unseen_answer 3 live')
    add('expert','expert',5,'run 80 12 original','run 80 12 fresh',
        'paths 80 12 original','paths 80 12 fresh','recurrent 80 12 original',
        'recurrent 80 12 fresh','lag 80 12 original','lag 80 12 fresh',
        'disentangle 80 12 original','disentangle 80 12 fresh',
        'joint 80 12 original','joint 80 12 fresh', 'mixed 80 6 original','mixed 80 6 fresh',
        'continuation 80 3 original','continuation 80 3 fresh',
        'natural 80 6 original','natural 80 6 fresh','second 80 original','second 80 fresh',
        'overlap 5 different shared donors','columns q25 8','columns q4 4','query 8','reset 2',
        'history 12 original','history 12 fresh','signals 12 original','signals 12 fresh',RESIDENT_LAYERS='0')
    for key,bs in [('q25',64),('q35s',48),('q4',80)]:
        add('separate','separate',5,f'run {key} {bs} original fresh',**({'RESIDENT_LAYERS':'0'}if key=='q4'else {}))
    add('isolated','isolated',5,'run q25 54 original fresh','run q35s 48 original fresh','merge q25 54 original fresh','merge q35s 48 original fresh')
    add('digit_rule','digit_rule',5,'extract q25 54 original fresh','extract q35s 48 original fresh',
             'causal q25 6 3 original fresh','causal q35s 4 2 original fresh',
             'transport q25 4 original fresh times','transport q35s 2 original fresh times',
             'native q25 10 original fresh times','native q35s 4 original fresh times',
             'cut q25 4 original fresh times','calibrate q25 original fresh times',
             'calibrate q35s original fresh times')
    add('compact','compact',5,'capture q25 54 original fresh','capture q35s 48 original fresh',
        'suffix q25 54 original fresh','suffix q35s 48 original fresh',
        'intervene q25 original fresh times','intervene q35s original fresh times',
        'late_capture q25 54 original fresh','late_capture q35s 48 original fresh')
    for key,bs in [('sm2',8),('sm3',10),('olmo',12),('g41',7),('g42',7)]:
        add('whole','whole',5,f'run {key} {bs} dev heads free combine equal')
        if key in ('g41','g42'):
            add('whole','whole',5,f'mixing {key} 20 12')
            add('whole','whole',5,f'width {key} 11')
            add('whole','whole',5,f'roles {key} 12 10')
            add('whole','whole',5,f'same_width {key} 12 10')
    # The prompt shifts and chat experiments consume selection from the
    # development scans. Recompute it even in a standalone invocation.
    add('generalization','recent',5,'stability')
    add('generalization','generalization',5,'check --write')
    for key,bs in dict(q25=22,q35s=18,q35m=16,q35b=14,g4=16,q4=12,sm2=21,sm3=14,olmo=20,g41=11,g42=11).items():
        args={'RESIDENT_LAYERS':str(2 if key=='g4'else resident[key])}if key in resident else {}
        add('generalization','generalization',5,f'run_shift {key} {bs}',**args)
    add('generalization','generalization',4,'mirror 8')
    add('generalization','generalization',5,'reverse 2','adjacent 1')
    add('generalization','generalization',5,'notation q25 3','notation q35s 2',
        'steps q25 9','steps q35s 5')
    add('generalization','generalization',5,'across q25 24','across q35s 6')
    add('generalization','generalization',5,'across q4 7','two_reads 2',RESIDENT_LAYERS='0')
    add('generalization','generalization',5,'identity screen 4','identity test 24','identity control 24',
        'subtotal q25 48','subtotal q35s 16',
        'identity screen 1 --q35s','identity test 6 --q35s','identity control 6 --q35s')
    add('generalization','generalization',4,'key screen 6','key test 6','key control 6',
        'factor_exchange screen 6','factor_exchange test 6','factor_exchange control 6',
        'dot test 3','dot control 3')
    add('generalization','generalization',5,'recurrent test 4','recurrent control 4','chat q35s 10',
        'cuts q25 10','cuts q35s 3','chat q35m 10',
        'channels q25 5','channels q35s 2',
        'operator_test q25 8','operator_test q35s 3','compatibility 2',
        'arrival screen 1','arrival replay 1','arrival new 1','operation 2')
    add('generalization','generalization',5,'newline q35s 8','newline q35m 8')
    add('generalization','generalization',5,'chat g4 10','newline g4 5',RESIDENT_LAYERS='2')
    add('generalization','generalization',5,'chat q4 8','newline q4 4',RESIDENT_LAYERS='0')
    for op,bs in [('bridge_source',96),('bridge',16),('level',16)]:
        for key in ('q35m','q35b'):
            env = {'RESIDENT_LAYERS':'6' if op=='bridge_source' else '32'} if key=='q35b' else {}
            add('generalization','generalization',5,f'{op} {key} {bs}',**env)
    add('generalization','generalization',5,'axes',OPENBLAS_NUM_THREADS='6')
    add('generalization','generalization',5,'spelling q35m')
    add('generalization','generalization',5,'spelling q35b',RESIDENT_LAYERS='6')
    add('generalization','generalization',5,'cross_words q35m 4')
    add('generalization','generalization',5,'cross_words q35b 8',RESIDENT_LAYERS='32')
    add('generalization','generalization',5,'baseline q25 8')
    add('generalization','generalization',5,'baseline q35b 22',RESIDENT_LAYERS='32')
    add('generalization','generalization',5,'baseline_text q25')
    add('generalization','generalization',5,'baseline_text q35b',RESIDENT_LAYERS='32')
    add('geometry','geometry',5,'matrices','experiment qa','experiment qb',OPENBLAS_NUM_THREADS='1')
    return jobs

def section_for(p):
    parts=p.parts
    if parts[0] in ('geometry','whole') and parts[1]!='data':return None
    if parts[0]=='recent':
        return parts[-1].split('_',1)[0]if parts[1]=='data'else None
    if parts[0]=='data':return None
    return parts[0]

def digest_jobs(root,commands):
    code=[root/'infer.py',root/'reproduce.py',*sorted(root.glob('*/*.py'))]
    h=hashlib.sha256()
    for f in code:
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    for line in commands:h.update(line.show().encode())
    return h.hexdigest()

def prepare(directory,sections,commands):
    # Leave out exactly the inference outputs requested. Retain inputs
    # from other studies so a single group can be rerun on its own.
    if not directory.is_absolute():raise ValueError(directory)
    if directory==ROOT or ROOT in directory.parents:
        raise SystemExit('Choose a separate directory outside the archive.')
    signature=digest_jobs(ROOT,commands)
    wanted=set(sections)
    products=[]
    directory.mkdir(parents=True,exist_ok=False)
    for group in ('tables','figures'):(directory/group).mkdir()
    source=[ROOT/'infer.py',ROOT/'reproduce.py',*ROOT.glob('*/*.py'),ROOT/'explorer/template.html']
    keep=[s.relative_to(ROOT)for s in source]
    for p in reproduce.observations():
        if section_for(p)in wanted:
            products.append(str(p))
        else:keep.append(p)
    unknown=wanted-set(section_for(p)for p in reproduce.observations())
    if unknown:raise ValueError('No archived outputs for '+str(unknown))
    for p in keep:
        (directory/p).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/p,directory/p)
    for entry in products:(directory/entry).parent.mkdir(parents=True,exist_ok=True)
    for part in ('logs','checkpoints','reproducibility'):(directory/part).mkdir()
    state=dict(sha=signature,groups=sorted(wanted),next_job=0,expected=products)
    (directory/'plan.json').write_text(json.dumps(state,indent=2)+'\n')
    (directory/'commands.txt').write_text(''.join(c.show()+'\n'for c in commands))
    assert signature==digest_jobs(directory,commands)
    return state

def environment(job,directory):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
             TRIAL_CACHE=str(directory/'checkpoints'),UPPER_CACHE=str(directory/'checkpoints'/'calculator'))
    for k in ('PYTHONPATH','RESIDENT_LAYERS','Q4_VENDOR','Q35B_REFERENCE','PYTHONOPTIMIZE'):
        env.pop(k,None)
    return {**env,**job.environment}

def execute(directory,commands,state,interpreters):
    if not __debug__:raise SystemExit('Use normal Python with assertions enabled.')
    for version in {j.generation for j in commands}:
        args=[interpreters[version],'-c',
            "import sys,torch,transformers;print(sys.executable,torch.__version__,transformers.__version__);"
            f"assert transformers.__version__.split('.')[0]=='{version}';assert torch.cuda.is_available()"]
        subprocess.run(args,cwd=directory,check=True,env=environment(next(j for j in commands if j.generation==version),directory))
    for index,job in enumerate(commands):
        if index<state['next_job']:continue
        start=time.monotonic()
        print(f'{index+1}/{len(commands)}',job.show(),flush=True)
        log=directory/'logs'/f'{index+1:03d}-{job.arguments[0]}.log'
        with log.open('a')as output:
            p=subprocess.run([interpreters[job.generation],'-u',*job.arguments],
                         cwd=directory/job.directory,env=environment(job,directory),
                         stdout=output,stderr=subprocess.STDOUT)
        if p.returncode:
            raise SystemExit(f'Command failed. Inspect {log} before resuming.')
        state['next_job']=index+1
        temp=directory/'plan.tmp'
        temp.write_text(json.dumps(state,indent=2)+'\n')
        temp.replace(directory/'plan.json')
        print(f'Completed in {time.monotonic()-start:.1f} seconds.',flush=True)
    missing=[p for p in state['expected']if not (directory/p).is_file()or not (directory/p).stat().st_size]
    if missing:raise SystemExit('Missing outputs in the new run\n'+'\n'.join(missing))
    print('Inference finished. Run the offline checks in this new directory.')
    print('  '+shlex.join(['cd',str(directory)])+' && python reproduce.py --write --new-observations')

def main():
    specs=protocol()
    groups=list(dict.fromkeys(j.section for j in specs))
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--only',choices=groups,nargs='+',help='Other phases use archived observations.')
    dest=arg.add_mutually_exclusive_group()
    dest.add_argument('--prepare',type=Path,help='Prepare a fresh directory without starting inference.')
    dest.add_argument('--run',type=Path,help='Prepare a new directory, then run the selected commands.')
    dest.add_argument('--resume',type=Path,help='Continue the existing run with the same program sources.')
    arg.add_argument('--py4',default=os.getenv('PY4','python'),help='Python executable for Transformers 4.')
    arg.add_argument('--py5',default=os.getenv('PY5','python'),help='Python executable for Transformers 5.')
    args=arg.parse_args()
    if args.resume:
        state=json.loads((args.resume/'plan.json').read_text())
        if args.only and set(args.only)!=set(state['groups']):arg.error('Use the original selection when resuming.')
        args.only=state['groups']
    chosen=args.only or groups
    commands=[j for j in specs if j.section in chosen]
    target=args.run or args.prepare or args.resume
    if target is None:
        for job in commands: print(job.show())
        return
    folder=target.expanduser().resolve()
    reproduce.verify_inventory()
    if args.resume:
        if state['sha']!=digest_jobs(ROOT,commands)or state['sha']!=digest_jobs(folder,commands):
            raise ValueError('Code or invocation sequence changed. Use a fresh directory.')
    else:state=prepare(folder,chosen,commands)
    if args.prepare:return
    # Dereferencing venv/bin/python would silently leave the requested venv.
    exe={v:str(Path(k).expanduser().absolute())if '/'in k else k for v,k in [(4,args.py4),(5,args.py5)]}
    execute(folder,commands,state,exe)

if __name__=='__main__':main()
