"""Build the self-contained evidence browser directly from generated token IDs."""
from pathlib import Path
import json
import gzip
import sys
from extra import assigned, natural_examples, screen, upper
from roles import extend
from switches import extend as include_switches,histories
from interventions import extend as include_writes

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
LABELS={'q25':'Qwen2.5-0.5B','q35s':'Qwen3.5-0.8B','q35m':'Qwen3.5-4B','q35b':'Qwen3.5-9B-Base',
   'g4':'Gemma 4 12B IT','q4':'Qwen4-35B-A3B','sm2':'SmolLM2-1.7B','sm3':'SmolLM3-3B','olmo':'OLMo-2-0425-1B',
   'g41':'Granite 4.1-3B-Base','g42':'Granite 4.2-3B',
   'qa':'Qwen2.5-1.5B','qb':'Qwen3.5-2B'}

def data(path):
    return json.load(gzip.open(P/(path+'.json.gz')))

def decoder(meta):
    nl=meta.get('nl',[198])[0]
    digits=meta.get('digits',list(range(15,25)))
    mapping={tuple(tokens):i+100 for i,tokens in enumerate(meta['answers'])} if 'answers'in meta else {
             (digits[t//100],digits[t//10%10],digits[t%10]):t for t in range(100,1000)}
    length=len(next(iter(mapping)))+1
    def decode(ids):
        if len(ids)<length or ids[length-1]!=nl:return None
        return mapping.get(tuple(ids[:length-1]))
    return decode

class Book:
    def __init__(self,partial):
        self.pages=[]
        self.partial=partial

    def get(self,key,kind):
        group='whole' if key in ['sm2','sm3','olmo','g41','g42'] else 'recent'
        if key in ('qa','qb'):group='geometry'
        label=group+'/data/'+key+'_'+kind
        if self.partial and not (P/(label+'.json.gz')).exists():return None,None
        return data(label),label

    def page(self,subject,model,o,labels,note,sources,roles=None,start=None):
        dec=decoder(o['meta'])
        cases=o['cases'] if 'cases'in o else o['pairs']
        ids=o['ids'] if 'ids'in o else o['arms']
        labels=dict(labels)
        roles=roles or {}
        rect=len(cases[0])==4
        endpoints=('B','X','Y','J')if 'B'in ids else ('base','X','Y','goal')if rect else ('clean','target')
        parsed={k:list(map(dec,ids[k])) for k in set(endpoints)|set(labels)}
        assert all(len(v)==len(cases) for v in parsed.values())
        def targets(n,b,*y):
            if len(y)==1:return [n*b,n*y[0]]
            m,d=y
            return [n*b,m*b,n*d,m*d]
        truth=[targets(*r)for r in cases]
        keep=[int(all(parsed[h][j]==y for h,y in zip(endpoints,t)))for j,t in enumerate(truth)]
        dest=[roles.get(k,len(truth[0])-1) for k in labels]
        answer=list(zip(*(parsed[k]for k in labels)))
        wins=[sum(row[j]==y[t] and ok for row,y,ok in zip(answer,truth,keep)) for j,t in enumerate(dest)]
        base=[tuple(parsed[q][j] for q in endpoints)for j in range(len(cases))]
        condensed=[[case,*saved] for case,saved in zip(cases,answer)]
        exceptions={str(j):list(base[j])for j,ok in enumerate(keep)if not ok}
        assert len(exceptions)+sum(keep)==len(cases)
        first=cases.index(start) if start and start in cases else next((i for i,x in enumerate(keep)if x),0)
        self.pages.append(dict(subject=subject,model=LABELS[model],note=note,paths=sources,
               labels=list(labels.values()),goals=dest,ids=condensed,exceptions=exceptions,first=first,correct=wins))
        print(subject,LABELS[model],sum(keep),wins)
        return sum(keep),wins

    def central(self):
        a='circuit/data/natural_test'
        b='circuit/data/specificity'
        o,q=data(a),data(b)
        assert o['pairs']==q['pairs'] and all(o['arms'][k]==q['arms'][k]for k in ['clean','target'])
        o['arms'].update(q['arms'])
        n,h=self.page('The missed read','q25',o,[
            ('post15','Copy R and = before block 16'),('post16','Copy R and = after block 16'),
            ('post16_later78','Late copy + later H7 and H8 reads'),('7','Value via H7'),('8','Value via H8'),('78','Value via H7 and H8'),
            ('78_E','H7 and H8 at = only'),('78_later','H7 and H8 after = only'),('other','Other twelve heads'),
            ('mean','H7 and H8 with mean value'),('key','Change key only')],
            'R is the right digit. A value intervention changes how selected heads read it. A late copy leaves the block 16 cache unchanged.',[a,b],start=[34,6,3])
        assert n==2204 and h[:6]==[2162,524,2159,1535,3,2048]
        rows, panel = natural_examples(o, decoder(o["meta"]))
        n,h = self.page("Same answer, different factors", "q25", panel, [
            ("equal_7", "Same-answer source via H7"), ("equal", "Same-answer source via H7 and H8"),
            ("7", "Goal source via H7"), ("78", "Goal source via H7 and H8")],
            "The start and the source give the same product. Reading just the source’s multiplier predicts the goal. A direct copy of its answer predicts the starting product.",
            [a], start=[34, 6, 3])
        assert n == 404 and h[:2] == [283, 394]
        self.pages[-1].update(mode="equal", rows=rows)
        for demo in ("original", "new"):
            self.pages.append(upper(data, demo))
        for demo in ("original", "new"):
            self.pages.append(screen(data, demo))
        for demo in ("original", "fresh"):
            self.pages.append(assigned(data, demo, self.partial))

        for prefix,subject in [('original','Restricted computation'),('new','Different demonstrations')]:
            label='links/data/bounded_'+prefix
            o=data(label)
            labels=[('unrestricted','Unrestricted mean edit'),('triad','H7, H8 and MLP 20 only'),
               ('stack','H7, H8 and MLPs 16–23'),('free_reads','Also three heads at block 22'),
               ('bounded','Restrict those heads to reading ='),('V','Only the value at ='),('K','Only the key at ='),
               ('only21','Only MLP 21 changes the source'),('except21','Source without MLP 21')]
            if prefix=='original':labels+=[('drop_r7','Restore H7'),('drop_r8','Restore H8'),('drop_m20','Restore MLP 20'),
                           ('drop_m21','Restore MLP 21'),('tens','Read = only for the tens digit'),('units','Read = only for the units digit')]
            n,h=self.page(subject,'q25',o,labels,
               'Both branches receive the generated tokens. The restricted version allows heads 0, 4 and 6 in block 22 to read a changed key and value only at the equals sign. Restorations start from this version.',
               [label],start=[34,6,3])
            assert (n,h[4])==((2164,1779)if prefix=='original'else(2255,1824))

    def more(self,key):
        o,path=self.get(key,'free')
        if o:
            i=o['site']
            j=o['split']
            n,h=self.page('Right operand',key,o,[
             ('before',f'R before block {j}'),('after',f'R after block {j}'),('best','Best head'),('pair','Top two heads'),
             ('rest','Other heads'),('v',f'All heads in block {i}'),('vM','Also hold the receiver MLP fixed'),
             ('vE','Value at = only'),('vL','Value after = only'),
             ('suffix_post',f'R and = after block {j}'),('rescue','Late copy + later value reads')],
               f'Block {j} has the largest drop in residual transfer. Block {i} has the most effective single value read. All choices use development cases.',[path])
        if key in ('qa','qb'):return
        o,path=self.get(key,'combine')
        if o:
            self.page('Two operands',key,o,[('left','Left only'),('right','Right only'),('joint','Both changes'),
                ('pair','Two heads on the right'),('block','Fix the MLP'),('insert','Insert just the MLP response'),
                ('add','Sum of individual changes'),('norm','Sum with matching size')],
                'Left values come from the left-only equation and right values from the right-only equation. The joint intervention uses neither the target prompt nor its activations.',[path],roles={'left':1,'right':2})
        if key in ('q35m','q35b'):
            for phase,title in [('original','Two reads'),('extra','Two reads on 918 more')]:
                o,path=self.get(key,'repeat_'+phase)
                if not o:continue
                case_count = 918 if phase=='extra' else 200
                n_joint = len({(m,d) for n,b,m,d in o['cases']})
                assert len(o['cases'])==case_count and o['sites']==[19,23]
                examples = 'three new examples' if phase=='extra' else 'the original two examples'
                self.page(title,key,o,[
                    ('L','Left only, both blocks'),('Y2','Right only, both blocks'),('first','Joint at block 19'),('last','Joint at block 23'),
                    ('T','Block 19 + tens at 23'),('U','Block 19 + units at 23'),('R','Block 19 + right at 23'),
                    ('TU','Block 19 + both left digits at 23'),('TR','Block 19 + tens and right at 23'),
                    ('UR','Block 19 + units and right at 23'),('E','Repeat at = only'),('later','Repeat after = only'),
                    ('full','All values at both blocks')],
                    f'{case_count} cases use {examples} and cover {n_joint} distinct joint equations. Tens and units are positions in the left operand. Repeat changes all three reads at block 19 and repeats them at block 23 only for the indicated queries.',[path],
                    roles={'L':1,'Y2':2},start=[38,6,79,9]if phase=='extra'else None)
        for layer in {'q25':[20],'q35s':[17,19],'q35m':[23],'q35b':[23]}.get(key,[]):
            o,path=self.get(key,'greedy_natural_'+str(layer))
            if not o:continue
            self.page('Mixed term'+(' at M19' if layer==19 else ''),key,o,[
                   ('J','Original write'),('sum','Additive estimate'),('mixed','Additive + mixed term'),
                   ('no_c','Subtract mixed term'),('matched','Subtract and match size')],
               f'The target equation runs normally except at MLP {layer}. Three other equations on the same generated history supply the estimated interaction. The target residual skip stays intact.',[path])

def main(partial=False):
    book=Book(partial)
    book.central()
    include_writes(book,LABELS['q25'])
    include_switches(book,data,LABELS)
    extend(book,data,LABELS)
    histories(book,data)
    for key in LABELS:book.more(key)
    payload=json.dumps(book.pages,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    assert '<'not in payload
    template=(ROOT/'template.html').read_text()
    assert template.count('<!--ARCHIVE-->')==1
    out=ROOT/('preview.html' if partial else 'evidence.html')
    out.write_text(template.replace('<!--ARCHIVE-->',payload))
    print('wrote',out.name,out.stat().st_size)
if __name__=='__main__':main('--preview'in sys.argv)
