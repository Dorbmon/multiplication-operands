"""Exact readouts from the factorial interventions. All switches use saved runs."""
from base64 import b64encode,b64decode
from pathlib import Path

import numpy as np

from extra import numeral
from roles import packed


def codebook(values):
    """Order the masks for run-length coding only. Never change an experiment's bit numbering."""
    n,k=values.shape
    bits=k.bit_length()-1
    assert k==1<<bits and 0<=values.min() and values.max()<1024
    masks=np.arange(k)
    steps=sorted(range(bits),key=lambda b:np.count_nonzero(values!=values[:,masks^(1<<b)]))
    lookup=sum(((masks>>j)&1)<<i for i,j in enumerate(steps))
    z=values[:,np.argsort(lookup)]
    assert np.array_equal(z[:,lookup],values)
    changes=np.ones_like(z,dtype=bool)
    changes[:,1:]=z[:,1:]!=z[:,:-1]
    start=np.flatnonzero(changes)
    lengths=np.diff(np.append(start,n*k))
    words=z[changes].astype(np.uint32)+((lengths.astype(np.uint32)-1)<<10)
    codes=words.astype('<u4').view('u1').reshape(-1,4)[:,:3].tobytes()
    # Re-expand from the serialized bytes, including across row boundaries.
    recovered=np.frombuffer(codes,'u1').reshape(-1,3)@np.array([1,256,65536])
    check=np.repeat(recovered&1023,1+(recovered>>10)).reshape(n,k)
    assert np.array_equal(check[:,lookup],values)
    return dict(bytes=b64encode(codes).decode('ascii'),order=lookup.tolist())


def interactions(read,key,name):
    digit=key=='q25'
    file='circuit/data/sources_extra' if digit else f'whole/data/mixing_{key}_extra'
    src=read(file)
    sites=src['sites']
    rows=src['rows' if digit else 'cases']
    plan=src['plans' if digit else 'plan']
    full=(1<<len(sites))-1
    focus='M20' if digit else 'M36'
    def collect(k):return np.concatenate([x[k] for x in src['parts']])
    clean=collect('ordinary')[:,:4]
    ids=collect('winner' if digit else 'ids')
    replay=collect('answers')
    assert len(rows)==918 and ids.shape==(918,full+1)
    if digit:
        translate={15+i:i for i in range(10)}
        def parse(v):
            t=numeral(v)
            return t if t is not None and t>=100 else None
    else:
        translate={v[0]:i for i,v in enumerate(src['meta']['answers'],100)}
        def parse(v):return translate.get(v[0]) if v[1]==src['meta']['nl'][0] else None
    # The -1 sentinel is encoded as 0 to distinguish it from the digit zero.
    lookup=np.zeros(151936,dtype=np.uint16)
    for i,v in translate.items():lookup[i]=v+1
    coded=lookup[ids]
    arms={'full':'All local interactions'}
    if not digit:arms.update(hold_base='Hold M34 at original',both_M34='Additive M34')
    arms['omit_'+focus]='Remove local term at '+focus
    arms['stop_'+focus]='Remove response at '+focus
    arms['both_'+focus]='Remove both at '+focus
    arms['only_'+focus]=focus+' as the only source'
    arms.update(p95='Development selection')
    arms['none' if digit else 'off']='All local terms removed'
    chosen=[list(plan).index(k) for k in arms]
    labels=list(arms.values())
    ends=[[parse(v) for v in a] for a in clean]
    answers=[[parse(v) for v in a] for a in replay[:,chosen]]
    targets=[[n*b,m*b,n*d,m*d] for n,b,m,d in rows]
    assert all(len({x//100 for x in t})==4 for t in targets)
    detail=('H7, H8, H10 and H11 read the two operands at block 16. '
            'The switch result is the first digit. Later reads remain changed during generation.'
            if digit else 'Separate operand values change the reads at block 34. '
            'The switch result is the token containing the number. The newline is a separate prediction.')
    i=0 if digit else rows.index([61,9,34,7])
    page=packed('Where inputs interact',name,file,rows,ends,targets,labels,answers,
                detail+' The table below the switches requires the complete answer and newline.','sources',i)
    comparison={'q25':(661,495,109,347,610),'g41':(918,866,110,833,866),'g42':(918,893,82,858,893)}
    keep=np.array([a==b for a,b in zip(ends,targets,strict=True)])
    value=np.array([t[-1] for t in targets])
    wins=coded[:,full]==1+(value//100 if digit else value)
    corr=dict(zip(arms,page['correct'],strict=True))
    assert (int(keep.sum()),corr['full'],corr['omit_'+focus],corr['stop_'+focus],
            int((keep&wins).sum()))==comparison[key]
    bit=1<<sites.index(focus)
    page.update(sites=sites,score='digit' if digit else 'number',matrix=codebook(coded),
                presets=[['All',full],['Without '+focus,full^bit],[focus+' only',bit],
                         ['Development choice',plan['p95'][1]],['None',0]])
    return page


def independent(raw,tag,mode,route):
    title='Earlier reads' if route else 'Independent inputs'
    stem='access' if route else 'partition'
    path=f'circuit/data/{stem}_{tag}'
    values=[]
    labels=['Small','Large']
    names=list(raw['plans'] if route else raw['plans'][mode])
    assert names[:64]==list(map(str,range(64)))
    for b in ('small','large'):
        ids=np.concatenate([(t if route else t['runs'])[b][mode]['ids'] for t in raw['parts']])
        values.append(np.array([numeral(v) or 0 for v in ids.reshape(-1,4)],dtype='<u2').reshape(ids.shape[:2]))
    cases=raw['rows']
    assert raw['background']=={'small':[24,5],'large':[86,9]} and len(cases)==539
    targets=np.prod(cases,axis=1)
    a,b=values
    scored=(a==targets[:,None])&(b==targets[:,None])
    if route:
        bits=['Skip · left','Skip · right','Query · left','Query · right','Memory · left','Memory · right']
        arms={'0':'No earlier access','3':'Skip only','12':'Query only','48':'Memory only',
              '15':'Skip and query','51':'Skip and memory','60':'Query and memory','63':'All three paths',
              'b10m7':'Access at 10 and 16','b14m7':'Access at 14 and 16'}
        presets=[['All',63],['Skip only',3],['Query only',12],['Memory only',48],['None',0]]
        note=('Both inputs are available at block 16 and neither is available after it. '
              'Choose which parts of block 16 can also use the earlier reads. Memory includes the keys and values of the equals sign and answer tokens.')
    else:
        bits=['Left · 0–15','Left · 16','Left · 17–23','Right · 0–15','Right · 16','Right · 17–23']
        arms={'0':'Neither input','9':'Before 16','18':'Only 16','45':'All except 16',
              '23':'Right only at 16','58':'Left only at 16','27':'Through 16','63':'All blocks','plus':'Also change the sign state'}
        if mode=='token':arms['actual']='Joint equation control'
        presets=[['All',63],['Only 16',18],['Except 16',45],['Through 16',27],['None',0]]
        note=('Choose which blocks can read the two inputs. The sign stays fixed in this comparison. '
              'Only the joint control uses the requested left number in the prefix for the right digit.')
    def display(x,y):
        if x==y:return int(x) or None
        return f'{x or "—"} / {y or "—"}'
    indices=[names.index(k) for k in arms]
    full_label='First MLP' if mode=='first' else 'Tokens'
    label='Qwen2.5-0.5B · '+full_label+' · '+('Original' if tag=='original' else 'Fresh')
    start=cases.index([34,6])
    pairs=np.stack([a[:,:64],b[:,:64]],axis=2).astype('<u2')
    assert pairs.shape==(539,64,2)
    return dict(subject=title,model=label,paths=[path],first=start,sites=bits,presets=presets,note=note,
                ids=[[r,*[display(a[i,j],b[i,j]) for j in indices]] for i,r in enumerate(cases)],
                goals=[0]*len(arms),labels=list(arms.values()),correct=scored[:,indices].sum(0).tolist(),
                matrix=dict(bytes=b64encode(pairs.tobytes()).decode('ascii')),exceptions={},
                entry=mode,mode='independent',score='both',backgrounds=labels)


def histories(book,read):
    """Put the units-only switches next to the actual four-token answers."""
    for p in book.pages:
        if p.get('mode')!='digits' or ' · Reset · ' not in p['model']:continue
        src=p['paths'][0]
        name=src.replace('reset_q4','history_q4')
        if book.partial and not (Path(__file__).resolve().parents[1]/(name+'.json.gz')).exists():continue
        raw=read(name)
        base=read(src)
        assert raw['rows']==base['rows']==[t[0] for t in p['ids']]
        assert raw['bits']==[q+str(i) for i in range(33,40) for q in 'EH' if q=='E' or i>33]
        assert raw['meta']==base['meta'] and len(raw['rows'])==147
        def decode(b):
            return np.frombuffer(b64decode(b['ids'],validate=True),'<i4').reshape(8192,b['n'],4)
        y=np.concatenate([decode(b) for b in raw['parts']],axis=1)
        original=np.concatenate([t['ids'] for t in base['parts']],axis=1)
        for name0,index in [('keep',0),('reset',-1)]:
            idx=[base['names'].index(f'ME_{name0}_{u}') for u in ('mb','md','rb','rd')]
            assert np.array_equal(y[index],original[idx,:,2].T)
        codes=np.where((y>=15)&(y<=24),y-14,0).reshape(8192,-1).T
        e=sum(1<<j for j,k in enumerate(raw['bits']) if k.startswith('E'))
        p['paths'].append(name)
        p.update(score='history',sites=raw['bits'],matrix=codebook(codes),first=raw['rows'].index([19,7,8,64,84,2]),
                 presets=[['Reset',8191],['Equals only',e],['Hundreds only',8191^e],['Keep',0],
                          ['H37 and H38',1280],['H37, H38, E34, E38',1794]],
                 matrixTitle='Which states supply the units prediction?',
                 matrixNote='Each check takes a state from Reset. E is the equals sign and H is the generated hundreds digit. The number gives the block. These switches score the third token alone. The table scores the entire answer.')


def competing(book,read,tag):
    path=f'circuit/data/conflict_{tag}'
    ref=f'circuit/data/before_{tag}'
    raw=read(path)
    cases=raw['rows']
    assert len(cases)==539 and raw['background']=={'small':[24,5],'large':[86,9]}
    def decode(obj,indices):
        xs=[]
        for back in ('small','large'):
            tokens=np.concatenate([r[back]['ids'] for r in obj['parts']])[:,indices]
            xs.append(np.array([numeral(a) or 0 for a in tokens.reshape(-1,4)],dtype='<u2').reshape(tokens.shape[:2]))
        return np.stack(xs,axis=2)
    def display(a,b):
        if a==b:return int(a) or None
        return f'{a or "—"} / {b or "—"}'
    arms={'match':'Earlier digit matches','fixed':'Background digit',
          'mean':'Mean over all 9 digits','omit':'Mean over 8 other digits',
          **{str(i):f'Earlier digit {i}' for i in range(1,10)},
          'onlypair':'Only blocks 10 and 14','droppair':'Except blocks 10 and 14','time5':'Only queries 1 and 3'}
    y=decode(raw,[list(raw['plans']).index(k) for k in arms])
    ids=[[r,*[display(*w) for w in ys]] for r,ys in zip(cases,y,strict=True)]
    correct=(y==np.prod(cases,axis=1)[:,None,None]).all(2).sum(0).tolist()
    assert correct[:4]==([444,319,387,373] if tag=='original' else [460,337,412,392])
    label=' · '+('Original' if tag=='original' else 'Fresh')
    base=dict(subject='Competing multipliers',first=cases.index([70,7]),ids=ids,goals=[0]*len(arms),
        labels=list(arms.values()),correct=correct,exceptions={},entry='conflict',mode='independent',
        score='both',note='Block 16 receives both requested operands. Change the earlier multiplier only in the calculation that bypasses its attention. The table tests the earlier digit in every earlier block unless specified.')
    if book.partial and not (Path(__file__).resolve().parents[1]/(ref+'.json.gz')).exists():
        book.pages.append(dict(base,paths=[path],model='Qwen2.5-0.5B'+label))
        return
    obs=read(ref)
    assert obs['chosen']==[4,13] and obs['rows']==cases and obs['background']==raw['background']
    for k,task,source,start in [('12','Give 1','one','the requested digit'),
                                ('01','Supply','the requested digit','the background digit'),
                                ('10','Withhold','the background digit','the requested digit'),
                                ('21','Restore','the requested digit','one')]:
        z=decode(obs,[list(obs['plan']).index(f'm{k}_{i}') for i in range(16)])
        col={'12':0,'01':1,'10':0,'21':4}[k]
        assert np.array_equal(z[:,0],y[:,col])
        book.pages.append(dict(base,model='Qwen2.5-0.5B · '+task+label,paths=[path,ref],
            sites=['10 H4 · Key','10 H4 · Value','14 H13 · Key','14 H13 · Value'],
            presets=[['Both heads',15],['Keys only',5],['Values only',10],['Block 10',3],['Block 14',12],['Neither',0]],
            matrix=dict(bytes=b64encode(z.astype('<u2').tobytes()).decode('ascii')),
            matrixTitle='What do these two earlier heads read?',
            matrixNote=f'All earlier heads read {start} except for checked inputs, which use {source}. The first number is the block. The two outputs are for 24 × 5 and 86 × 9 respectively.'))


def eight(book,read):
    """The two outputs here use two layouts of examples, with no fixed question."""
    paths=['decoder/data/eight_'+k for k in ('original','new')]
    if book.partial and not all((Path(__file__).resolve().parents[1]/(p+'.json.gz')).exists() for p in paths):
        return
    arms={'0':'No input reads','224':'Three left reads','226':'Four selected reads',
          '240':'Three left and H8 right','242':'Three left and both right',
          '237':'Six left reads','239':'Six left and H7 right','253':'Six left and H8 right',
          '255':'Eight selected reads','outside_8':'Eight selected outside 16',
          'only16':'All 56 at block 16','drop16':'All except block 16',
          'only78':'Right only to H7 and H8','all_no78':'Omit both right reads','all':'All 1,344 reads'}
    values=[]
    for i,p in enumerate(paths):
        obs=read(p)
        if not i:rows=obs['rows']
        assert obs['rows']==rows and obs['names']==['0U','7R','8T','8U','8R','10U','11T','11U']
        if not i:labels=obs['names']
        values.append(np.array([[numeral(x) or 0 for x in obs['results'][k]['ids']]
                        for k in [*map(str,range(256)),*list(arms)[9:]]],dtype='<u2').T)
    def merged(a,b):
        if a==b:return int(a) or None
        return f'{a or "—"} / {b or "—"}'
    x=np.stack(values,axis=2)
    targets=np.prod(rows,axis=1)
    assert x.shape==(539,262,2)
    show=x[:,[int(k) for k in list(arms)[:9]]+list(range(256,262))]
    scores=(show==targets[:,None,None]).all(-1).sum(0).tolist()
    desc={'U':'left units','T':'left tens','R':'right digit'}
    sites=[f'H{k[:-1]} · {desc[k[-1]]}' for k in labels]
    book.pages.append(dict(subject='Eight reads in block 16',model='Qwen2.5-0.5B',paths=paths,
        first=rows.index([34,6]),mode='independent',entry='eight',score='both',sites=sites,
        matrix=dict(bytes=b64encode(x[:,:256].astype('<u2').tobytes()).decode('ascii')),
        matrixTitle='Which heads receive the requested inputs?',
        matrixNote='Each check supplies the key and value at that input to one head in block 16. The other reads of the question use fixed means. The results use two different sets of demonstrations.',
        presets=[['All eight',255],['Four selected',226],['H7 right only',239],['H8 right only',253],
                 ['Neither right',237],['No reads',0]],
        note='The left input comes from a prefix ending at the multiplication sign. The right digit comes from averages over 29 other left numbers. We selected these eight connections without checking arithmetic answers.',
        ids=[[r,*[merged(*v) for v in row]] for r,row in zip(rows,show,strict=True)],
        goals=[0]*len(arms),labels=list(arms.values()),correct=scores,exceptions={}))


def extend(book,read,models):
    for k in ('q25','g41','g42'):book.pages.append(interactions(read,k,models[k]))
    eight(book,read)
    for route in (False,True):
        stem='access' if route else 'partition'
        for tag in ('original','new'):
            name=f'circuit/data/{stem}_{tag}'
            if book.partial and not (Path(__file__).resolve().parents[1]/(name+'.json.gz')).exists():continue
            raw=read(name)
            for mode in ('token','first'):
                book.pages.append(independent(raw,tag,mode,route))
    for tag in ('original','new'):competing(book,read,tag)
