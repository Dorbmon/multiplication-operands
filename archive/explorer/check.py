"""Optional browser smoke test for the generated local document."""
import sys,os
from pathlib import Path
from playwright.sync_api import sync_playwright

source=Path(__file__).with_name(sys.argv[1]if len(sys.argv)>1 else 'evidence.html').resolve()
with sync_playwright()as engine:
    browser=engine.chromium.launch(executable_path=os.getenv("CHROMIUM"))
    page=browser.new_page(viewport={'width':1070,'height':920})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:errors.append(r.url)if not r.url.startswith('file://')else None)
    page.goto(source.as_uri())
    assert not errors,errors
    assert '34 × 6 = 204'in page.inner_text('#equations')
    assert [q.inner_text() for q in page.locator('#conditions tr td:nth-child(3)').all()][:3]==['✓ 102','× 104','✓ 102']
    assert page.inner_text('#summary')=='2,204 of 2,510 cases shown'
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-desktop.png',full_page=True)
    for width in [320,375,680,760,1040]:
        page.set_viewport_size({'width':width,'height':920})
        count=page.evaluate('''() => {
           const sel=id=>document.getElementById(id)
           let n=0;
           for(const a of sel("experiment").options){
             sel("experiment").value=a.value;sel("experiment").onchange();
             for(const b of sel("model").options){
               sel("model").value=b.value;sel("model").onchange();
               for(const c of sel("eligibility").options){
                 if(c.disabled)continue;
                 sel("eligibility").value=c.value;sel("eligibility").onchange();
                 if(document.documentElement.scrollWidth>innerWidth)throw Error("overflow "+[a.value,b.value,c.value]);
                 if(!sel("conditions").children.length||!sel("choice").options.length)throw Error("empty table");
                 n++;
               }
             }
           }
           return n;
        }''')
        print(width,count,'views',len(errors),'errors')
    page.select_option('#eligibility','yes')
    page.set_viewport_size({'width':986,'height':912})
    page.select_option('#experiment','Setting two answer digits')
    page.select_option('#model','Qwen2.5-0.5B · Paths · Original')
    assert '13 × 8 = 104' in page.inner_text('#equations')
    assert '39 × 4 = 156' in page.inner_text('#equations')
    assert 'Out of 588 answers' in page.inner_text('#digit-denominator')
    first=page.locator('#conditions tr:first-child')
    assert first.locator('td:nth-child(2) .pair span').all_text_contents()==['154','157','194','197']
    assert first.locator('td:nth-child(3) .pair span').all_text_contents()==['× 104','× 117','× 104','× 117']
    assert first.locator('.rate>span:nth-child(2)').inner_text()=='15'
    page.select_option('#digit-test','four')
    assert first.locator('.rate>span:nth-child(2)').inner_text()=='0'
    assert 'Out of 147 groups' in page.inner_text('#digit-denominator')
    page.select_option('#eligibility','yes')
    assert 'Out of 107 groups' in page.inner_text('#digit-denominator')
    page.select_option('#digit-test','single')
    assert 'Out of 428 answers' in page.inner_text('#digit-denominator')
    def answer_counts():
        return page.evaluate("""() => Object.fromEntries(Array.from(document.querySelectorAll(
          '#conditions tr'),r=>[r.cells[0].textContent,Number(r.querySelector('.rate>span:nth-child(2)').textContent.replaceAll(',',''))]))""")
    page.select_option('#experiment','Can one channel set the tens?')
    for tag,low,high,counts in [('Original','40.00','28.89',[0,0,229,235,234]),('Fresh','51.63','48.01',[0,0,203,214,213])]:
        page.select_option('#model','Qwen2.5-0.5B · '+tag)
        page.get_by_role('button',name="Worked example",exact=True).click()
        assert '44 × 4 = 176' in page.inner_text('#equations')
        assert '51 × 6' in page.inner_text('#level-source option:checked')
        assert low in page.inner_text('#limit-read') and high in page.inner_text('#limit-read')
        assert list(answer_counts().values())==counts
        def outs():
            return page.locator('#conditions tr td:nth-child(3)').all_text_contents()
        assert outs()==(['× 1']*2 if tag=='Original' else ['× 7']*2)+['✓ 3']*3
        if len(sys.argv)>2 and tag=='Original':page.screenshot(path=sys.argv[2]+'-limits.png',full_page=True)
        page.get_by_role('button',name="Use own value",exact=True).click()
        assert outs()==['× 7']*5
        page.select_option('#level-target','7')
        assert outs()==['✓ 7']*5
        page.locator('#amplitude').press('End')
        assert page.input_value('#level-source')=='607'
        assert outs()[-1]=='× 3'
        page.select_option('#level-source','0')
        assert page.input_value('#amplitude')=='0'
        assert outs()[0]=='✓ 7'
    page.select_option('#experiment','Setting two answer digits')
    for tag,totals,groups in [('Original',[14,67,364],38),('Fresh',[11,74,377],43)]:
        page.select_option('#model','Qwen2.5-0.5B · Writes · '+tag)
        page.select_option('#eligibility','all')
        page.select_option('#digit-test','single')
        counts=answer_counts()
        assert [counts[k] for k in ('M20 at =','M20 at H','M16 to M23 at H')]==totals
        page.select_option('#digit-test','four')
        counts=answer_counts()
        assert counts['M16 to M23 at H']==groups
        assert all(counts[f'M{k} at H']==0 for k in range(16,24))
    page.select_option('#model','Qwen4-35B-A3B · Paths · Original')
    page.select_option('#digit-test','single')
    counts=answer_counts()
    assert [counts[k] for k in ('All effects of the change at =','Through the hundreds position only',
                                  'Only blocks 34, 36, 37 and 38','Full M32 write at =')]==[136,130,130,128]
    page.select_option('#digit-test','four')
    assert answer_counts()['Only blocks 34, 36, 37 and 38']==3
    page.select_option('#model','Qwen4-35B-A3B · Paths · Fresh')
    page.select_option('#digit-test','single')
    counts=answer_counts()
    assert [counts[k] for k in ('All effects of the change at =','Through the hundreds position only',
                                  'Only blocks 34, 36, 37 and 38','Full M32 write at =')]==[154,136,137,128]
    page.select_option('#digit-test','four')
    assert answer_counts()['Only blocks 34, 36, 37 and 38']==2
    for tag in ('Original','Fresh'):
        label='Qwen4-35B-A3B · Reset · '+tag
        if not page.locator('#model option').filter(has_text=label).count():
            assert source.name=='preview.html'
            continue
        page.select_option('#model',label)
        page.select_option('#eligibility','all')
        page.select_option('#digit-test','single')
        def me():
            d=answer_counts()
            return [d['M32 at = · '+k] for k in ('Keep','Reset')]
        first_pair=me()
        assert first_pair==([112,383] if tag=='Original' else [131,398])
        if page.locator('#matrix').is_visible():
            assert page.locator('#matrix-bits input').count()==13
            assert '19 × 7 = 133' in page.inner_text('#equations')
            if tag=='Original':
                assert page.locator('#matrix-result strong').all_text_contents()==['✓ 3','✓ 2','✓ 3','✓ 2']
            for label in ('Keep','Equals only','Hundreds only','Reset'):
                page.get_by_role('button',name=label,exact=True).click()
                assert 'of 588 correct digits' in page.inner_text('#matrix-result')
            page.get_by_role('button',name='H37 and H38',exact=True).click()
            assert ('393' if tag=='Original' else '357')+' of 588' in page.inner_text('#matrix-result')
            page.get_by_role('button',name='H37, H38, E34, E38',exact=True).click()
            assert page.locator('#matrix-bits input:checked').count()==4
            if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-q4history.png',full_page=True)
        else:assert source.name=='preview.html'
        page.select_option('#digit-test','four')
        assert me()==([1,36] if tag=='Original' else [1,38])
        if page.locator('#matrix').is_visible():
            assert 'of 147 groups with all four' in page.inner_text('#matrix-result')
    page.select_option('#digit-test','single')
    page.select_option('#eligibility','yes')
    page.select_option('#experiment','Same answer, different factors')
    assert '68 × 3 = 204' in page.inner_text('#equations')
    assert '34 × 3 = 102' in page.inner_text('#equations')
    assert page.inner_text('#summary')=='404 of 404 cases shown'
    assert '394' in page.inner_text('#conditions')
    page.select_option('#experiment','Changing the output map')
    for tag,wins in [('Original',[2003,1907,0,1979]),('Fresh',[2055,1952,0,2040])]:
        page.select_option('#model','Qwen2.5-0.5B · '+tag)
        page.select_option('#eligibility','yes')
        counts=answer_counts()
        assert [counts[k] for k in ('Both heads','Shared part','H11 at its own weight','H11 at pooled weight')]==wins
        assert '.npz.json' not in page.inner_text('#source')
    page.select_option('#experiment','Eight directions at M20')
    page.select_option('#model','Qwen2.5-0.5B · Original · Edited')
    page.select_option('#eligibility','yes')
    counts=answer_counts()
    assert [counts[k] for k in ('Full M20 change','Eight directions','Remaining directions')]==[2003,1708,711]
    page.select_option('#experiment','From M20 to the tens digit')
    for tag,scores,match,conflict in [('Original',[1734,1849,1954,2003],[263,210,238,237,256],'1,096'),
                                      ('Fresh',[1812,1893,1994,2055],[270,221,249,251,265],'1,156')]:
        page.select_option('#model','Qwen2.5-0.5B · '+tag)
        page.select_option('#eligibility','yes')
        counts=answer_counts()
        assert [counts[k] for k in ('New first digit alone','Channel 3533 alone','Three heads at the tens step','All later heads')]==scores
        assert '41 × 5 = 205' in page.inner_text('#equations')
        assert 'activation of channel 3533' in page.inner_text('#context')
        page.select_option('#eligibility','agree')
        for button,count in zip(('None','Channel only','Except 3533','All'),match[1:],strict=True):
            page.locator('#matrix-presets').get_by_role('button',name=button,exact=True).click()
            assert f"{count} of {match[0]} correct numbers" in page.inner_text('#matrix-result')
        page.select_option('#choice','481')
        page.locator('#matrix-presets').get_by_role('button',name='Channel only',exact=True).click()
        assert 'Number 287' in page.inner_text('#matrix-result')
        if tag=='Original' and len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-scalar.png',full_page=True)
        page.select_option('#eligibility','opposed')
        assert conflict+' of 2,510' in page.inner_text('#summary')
        page.select_option('#eligibility','yes')
    page.select_option('#experiment','A withheld factorization')
    for tag,wins in [('Original',[143,234,133,247]),('Fresh',[133,236,128,248])]:
        page.select_option('#model','Qwen2.5-0.5B · '+tag+' · M20')
        assert page.inner_text('#summary')=='320 of 320 cases shown'
        counts=answer_counts()
        assert [counts[k] for k in ('Additive fit','Include the high product','Within-answer correction','Complement of within-answer')]==wins
        assert '3 × 4 = 12' in page.inner_text('#equations')
        if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-held.png',full_page=True)
        page.select_option('#eligibility','yes')
        assert page.inner_text('#summary')=='306 of 320 cases shown'
    page.select_option('#experiment','Four operand reads')
    page.select_option('#model','Qwen2.5-0.5B · Original')
    assert page.inner_text('#read-answer')=='104 ↵'
    assert '34 × 6 = 204' in page.inner_text('#equations')
    assert '445' in page.inner_text('#conditions')
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-upper.png',full_page=True)
    page.select_option('#step-u','3')
    assert page.inner_text('#read-answer')=='102 ↵'
    page.select_option('#step-h','6')
    assert page.inner_text('#read-answer')=='202 ↵'
    page.select_option('#eligibility','diff')
    assert page.inner_text('#summary')=='7 of 539 cases shown'
    page.select_option('#eligibility','error')
    assert page.inner_text('#summary')=='89 of 539 cases shown'
    page.select_option('#model','Qwen2.5-0.5B · Fresh')
    assert page.inner_text('#summary')=='100 of 539 cases shown'
    assert page.inner_text('#read-answer')=='202 ↵'
    page.select_option('#step-u','6')
    assert page.inner_text('#read-answer')=='204 ↵'
    page.select_option('#eligibility','yes')
    page.select_option('#experiment','Every block')
    page.select_option('#model','Qwen2.5-0.5B')
    assert page.inner_text('#summary')=='49 of 54 cases shown'
    assert page.locator('#layers tr').count()==24
    assert '43 → 0' in page.inner_text('#layer-count')
    assert page.locator('#conditions tr').count()==4
    page.locator('#layer-less').click()
    assert page.locator('#layer').input_value()=='15'
    page.locator('#peak').click()
    assert page.locator('#layer').input_value()=='16'
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-depth.png',full_page=True)
    assert page.locator('#model option').count()==13
    for model,num,peak,prediction in [('Qwen2.5-1.5B',28,22,16),('Qwen3.5-2B',24,15,11)]:
        page.select_option('#model',model)
        assert page.locator('#layers tr').count()==num
        assert page.locator('#layer').input_value()==str(peak)
        assert f'was block {prediction}' in page.inner_text('#note')
    page.select_option('#model','Gemma 4 12B IT')
    assert page.locator('#layers tr').count()==48
    assert 'Sliding' in page.inner_text('#layer-reading')
    assert '51 → 0' in page.inner_text('#layer-count')
    page.select_option('#model','Qwen4-35B-A3B')
    assert 'Indexed' in page.inner_text('#layer-reading')
    page.locator('#layer-less').click()
    assert 'recurrence' in page.inner_text('#layer-reading')
    page.locator('#layer-view summary').click()
    assert page.locator('#layers .current').count()==1
    page.select_option('#model','OLMo-2-0425-1B')
    assert '44 → 4' in page.inner_text('#layer-count')
    page.locator('#layer').press('End')
    assert page.locator('#layer-more').is_disabled()
    page.locator('#layer').press('Home')
    assert page.locator('#layer-less').is_disabled()
    page.locator('#layer-view summary').click()
    for granite in ('Granite 4.1-3B-Base','Granite 4.2-3B'):
        page.select_option('#model',granite)
        assert page.locator('#layers tr').count()==40 and page.locator('#layer').input_value()=='34'
        assert '48 → 0' in page.inner_text('#layer-count')
    page.select_option('#experiment','Right operand')
    for model,hits in [('Granite 4.1-3B-Base',[168,0,144,164]),('Granite 4.2-3B',[184,0,163,185])]:
        page.select_option('#model',model)
        counts=answer_counts()
        assert [counts[k] for k in ('R before block 34','R after block 34','Top two heads','All heads in block 34')]==hits
    page.select_option('#experiment','Where inputs interact')
    page.select_option('#model','Qwen2.5-0.5B')
    page.select_option('#eligibility','yes')
    assert '610 of 661 correct first digits' in page.inner_text('#matrix-result')
    assert answer_counts()['All local interactions']==495
    page.locator('#matrix-bits input[value="64"]').uncheck()
    assert '154 of 661' in page.inner_text('#matrix-result') and 'First digit 6' in page.inner_text('#matrix-result')
    assert answer_counts()['Remove local term at M20']==109
    page.locator('#matrix-presets button').filter(has_text='M20 only').click()
    assert '118 of 661' in page.inner_text('#matrix-result')
    page.locator('#matrix-presets button').filter(has_text='None').click()
    assert '12 of 661' in page.inner_text('#matrix-result')
    for model,goal,total,lost in [('Granite 4.1-3B-Base',358,866,110),('Granite 4.2-3B',319,893,82)]:
        page.select_option('#model',model)
        assert f'{total} of 918 correct numbers' in page.inner_text('#matrix-result')
        page.locator('#matrix-presets button').filter(has_text='Without M36').click()
        assert f'Number {goal}' in page.inner_text('#matrix-result') and f'{lost} of 918' in page.inner_text('#matrix-result')
        assert answer_counts()['Remove local term at M36']==lost
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-interactions.png',full_page=True)
    page.select_option('#experiment','Eight reads in block 16')
    assert '34 × 6 = 204' in page.inner_text('#equations')
    assert page.locator('#matrix-bits input').count()==8
    assert answer_counts()['Eight selected reads']==447
    assert answer_counts()['All except block 16']==5
    for label,both,old,fresh in [('All eight',447,464,464),('Four selected',410,442,432),
                                  ('H7 right only',429,454,451),('H8 right only',147,176,199),
                                  ('Neither right',18,30,27),('No reads',0,1,1)]:
        page.get_by_role('button',name=label,exact=True).click()
        assert f'{both} of 539 correct in both · {old} original · {fresh} fresh' in page.inner_text('#matrix-result')
    page.get_by_role('button',name='Four selected',exact=True).click()
    page.locator('#matrix-bits input[value="32"]').uncheck()
    assert '240 of 539 correct in both' in page.inner_text('#matrix-result')
    page.locator('#matrix-bits input[value="32"]').check()
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-eight.png',full_page=True)
    page.select_option('#experiment','Independent inputs')
    for label,single,through,all_blocks in [('Tokens · Original',262,467,472),('First MLP · Original',253,441,445),
                                             ('Tokens · Fresh',303,487,496),('First MLP · Fresh',284,466,469)]:
        page.select_option('#model','Qwen2.5-0.5B · '+label)
        for mode,num in [('All',all_blocks),('Only 16',single),('Through 16',through),('Except 16',0)]:
            page.locator('#matrix-presets button').filter(has_text=mode).click()
            assert f'{num} of 539 correct in both' in page.inner_text('#matrix-result')
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-independent.png',full_page=True)
    page.select_option('#experiment','Earlier reads')
    for label,base,skip,query,memory,all_ in [('Original',262,444,316,270,467),('Fresh',303,460,352,313,487)]:
        page.select_option('#model','Qwen2.5-0.5B · Tokens · '+label)
        for mode,num in [('None',base),('Skip only',skip),('Query only',query),('Memory only',memory),('All',all_)]:
            page.locator('#matrix-presets button').filter(has_text=mode).click()
            assert f'{num} of 539 correct in both' in page.inner_text('#matrix-result')
    page.select_option('#experiment','Competing multipliers')
    for label,total,incomplete in [('Original',444,319),('Fresh',460,337)]:
        options=page.locator('#model option').all_text_contents()
        prefix='Qwen2.5-0.5B · '
        if prefix+label in options:
            assert source.name=='preview.html'
            page.select_option('#model',prefix+label)
        else:
            for kind,goal in [('Supply',incomplete),('Withhold',total),('Give 1',total)]:
                page.select_option('#model',prefix+kind+' · '+label)
                page.locator('#matrix-presets button').filter(has_text='Neither').click()
                assert f'{goal} of 539 correct in both' in page.inner_text('#matrix-result')
        assert '70 × 7 = 490' in page.inner_text('#equations')
        counts=answer_counts()
        assert counts['Earlier digit matches']==total and counts['Background digit']==incomplete
        row=page.locator('#conditions tr').filter(has_text='Earlier digit 1')
        assert '× 70' in row.inner_text()
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-conflict.png',full_page=True)
    page.select_option('#experiment','Two donors, one product')
    page.select_option('#model','Qwen3.5-9B-Base')
    assert '88 × 4 = 352' in page.inner_text('#equations')
    assert '704, 528' in page.inner_text('#context')
    assert '✓ 272, 272' in page.locator('#conditions tr:nth-child(4)').inner_text()
    assert page.inner_text('#summary')=='160 of 160 cases shown'
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-donor.png',full_page=True)
    page.select_option('#eligibility','partial')
    assert page.inner_text('#summary')=='2 of 160 cases shown'
    page.locator('#next').click()
    assert '93 × 4 = 372' in page.inner_text('#equations')
    assert '✓ 252, 252' in page.locator('#conditions tr:nth-child(4)').inner_text()
    page.select_option('#model','Qwen2.5-0.5B')
    assert page.inner_text('#summary')=='16 of 160 cases shown'
    page.select_option('#eligibility','no')
    assert page.inner_text('#summary')=='8 of 160 cases shown'
    page.select_option('#model','Qwen4-35B-A3B')
    assert page.inner_text('#summary')=='160 of 160 cases shown'
    assert '154' in page.locator('#conditions tr:nth-child(3)').inner_text()
    assert '151' in page.locator('#conditions tr:nth-child(7) td:nth-child(4)').inner_text()
    assert '33' in page.locator('#conditions tr:nth-child(8) td:nth-child(4)').inner_text()
    assert '52' in page.locator('#conditions tr:nth-child(9) td:nth-child(4)').inner_text()
    page.select_option('#eligibility','yes')
    page.select_option('#experiment','Same first digit')
    page.select_option('#model','Qwen3.5-9B-Base')
    assert page.inner_text('#summary')=='300 of 300 cases shown'
    assert '87' in page.locator('#conditions tr:nth-child(2) td:nth-child(4)').inner_text()
    assert '300' in page.locator('#conditions tr:nth-child(3) td:nth-child(4)').inner_text()
    assert '×' in page.locator('#conditions tr:nth-child(2) td:nth-child(3)').inner_text()
    assert '✓' in page.locator('#conditions tr:nth-child(3) td:nth-child(3)').inner_text()
    page.select_option('#model','Qwen4-35B-A3B')
    assert '292' in page.locator('#conditions tr:nth-child(2) td:nth-child(4)').inner_text()
    if page.locator('#experiment option[value="Paths to the units digit"]').count():
        page.select_option('#experiment','Paths to the units digit')
        assert 'Given' in page.inner_text('#context')
        assert 'Matched' in page.inner_text('#picked')
        assert page.locator('#conditions tr').count()==16
        page.select_option('#eligibility','old')
        assert '×' in page.locator('#conditions tr:nth-child(1) td:nth-child(3)').inner_text()
        assert '✓' in page.locator('#conditions tr:nth-child(4) td:nth-child(3)').inner_text()
        page.select_option('#eligibility','all')
        assert page.inner_text('#summary')=='300 of 300 cases shown'
        page.select_option('#eligibility','yes')
        if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-units.png',full_page=True)
    else:
        assert source.name=='preview.html'
    page.select_option('#experiment','Words from another model')
    page.select_option('#model','9B-Base → 4B')
    assert '30 × 9 = 270' in page.inner_text('#equations')
    assert '30 × 1 = 30' in page.inner_text('#equations')
    assert '× 30' in page.locator('#conditions tr:nth-child(3) td:nth-child(3)').inner_text()
    assert '✓ 30' in page.locator('#conditions tr:nth-child(4) td:nth-child(3)').inner_text()
    assert '190' in page.locator('#conditions tr:nth-child(4) td:nth-child(4)').inner_text()
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-words.png',full_page=True)
    page.select_option('#experiment','Between Qwen3.5 checkpoints')
    page.select_option('#model','9B-Base → 4B · Block 19')
    assert '199' in page.locator('#conditions tr:first-child').inner_text()
    page.select_option('#model','4B → 9B-Base · Block 19')
    assert '105' in page.locator('#conditions tr:first-child').inner_text()
    page.select_option('#experiment','Numbers outside equations')
    page.select_option('#model','Qwen2.5-0.5B')
    assert page.inner_text('#summary')=='479 of 479 cases shown'
    assert '394' in page.inner_text('#conditions')
    page.select_option('#model','Qwen3.5-0.8B')
    assert '389' in page.inner_text('#conditions')
    page.select_option('#experiment','Five routes at block 16')
    page.select_option('#model','Qwen2.5-0.5B · 1 to 2')
    assert page.inner_text('#summary')=='1,064 of 1,064 cases shown'
    assert '452 of 1,064' in page.inner_text('#live-combination')
    page.locator('#factors input[value="2"]').uncheck()
    assert '326 of 1,064' in page.inner_text('#live-combination')
    page.locator('#factors input[value="1"]').uncheck()
    assert '135 of 1,064' in page.inner_text('#live-combination')
    for box in page.locator('#factors input').all():box.check()
    assert '635 of 1,064' in page.inner_text('#live-combination')
    page.select_option('#model','Qwen2.5-0.5B · 2 to 3')
    assert '712 of 912' in page.inner_text('#live-combination')
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-routes.png',full_page=True)
    page.select_option('#experiment','One expert at block 32')
    assert not page.locator('#factors').is_visible()
    assert '180' in page.inner_text('#conditions')
    page.select_option('#experiment','Queries in chat')
    page.select_option('#model','Qwen3.5-0.8B')
    page.select_option('#eligibility','yes')
    assert page.inner_text('#summary')=='163 of 200 cases shown'
    assert '150' in page.inner_text('#conditions') and '142' in page.inner_text('#conditions')
    page.select_option('#model','Qwen3.5-4B')
    assert '55' in page.inner_text('#conditions')
    assert 'Skip the newline after the role' in page.inner_text('#conditions')
    page.select_option('#model','Qwen4-35B-A3B')
    counts=answer_counts()
    assert [counts[k] for k in ('All queries at block 27','All heads at 27 and 31','N-gram lookup alone',
            'Both inputs','Skip the newline after the role','Only the newline after the role')]==[111,163,0,200,2,49]
    page.select_option('#experiment','Which newline?')
    page.select_option('#model','Qwen3.5-0.8B')
    assert page.inner_text('#summary')=='96 of 200 cases shown'
    assert 'After · Skip assistant newline 22' in page.inner_text('#conditions')
    assert 'After · Skip user newline 19' in page.inner_text('#conditions')
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-newlines.png',full_page=True)
    page.select_option('#experiment','Expert 135 in chat')
    for prompt,scores in [('Original',[161,39,82,8,151]),('Before',[134,20,61,5,126]),('After',[160,94,127,5,158])]:
        page.select_option('#model','Qwen4-35B-A3B · '+prompt)
        page.select_option('#eligibility','yes')
        h=answer_counts()
        assert [h[k] for k in ('Both reads','Skip assistant newline in 27','Restore 135 at assistant newline',
                               'Give 135 to the original at that token','Use 135 from Both in Skip')]==scores
    page.select_option('#experiment','One M22 channel')
    assert page.locator('#channel-view').is_visible()
    assert 'rank 1 of 4,864' in page.inner_text('#ranking')
    assert page.locator('#channels tr:first-child td:nth-child(3)').inner_text()=='505'
    page.locator('#runner').click()
    assert page.locator('#channels tr:first-child td:nth-child(3)').inner_text()=='491'
    page.fill('#channel-id','4864')
    assert 'whole number' in page.inner_text('#ranking')
    page.locator('#winner').click()
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-screen.png',full_page=True)
    page.select_option('#model','Qwen2.5-0.5B · Fresh')
    assert page.locator('#channels tr:first-child td:nth-child(3)').inner_text()=='508'
    page.select_option('#experiment','An impossible digit')
    page.select_option('#eligibility','yes')
    assert '30 × 5 = 150' in page.inner_text('#equations')
    assert page.locator('#conditions tr:last-child td:nth-child(3)').inner_text()=='✓ 7'
    assert page.inner_text('#summary')=='818 of 2,786 cases shown'
    assert '601' in page.inner_text('#conditions')
    assert page.locator('#second').is_visible()
    page.select_option('#eligibility','all')
    assert 'Setting 122 retains 1,281 of 1,300 changes and 1,477 of 1,486 agreements' in page.inner_text('#second-output')
    for mask,count in [(16,'708'),(0,'0'),(511,'1,300')]:
        page.locator(f'#path-bits button[value="{mask}"]').click()
        assert f'Setting {mask} retains {count} of 1,300' in page.inner_text('#second-output')
    page.locator('#path-bits input[value="16"]').uncheck()
    assert 'Setting 495 retains 621 of 1,300' in page.inner_text('#second-output')
    page.locator('#path-bits button[value="122"]').click()
    page.select_option('#eligibility','yes')
    if source.name=='evidence.html':
        assert page.locator('#suffix-view').is_visible()
        assert len(page.locator('#suffix-values strong').all())==4
        assert page.locator('#suffix-values strong').last.inner_text().startswith('7')
    page.select_option('#model','Qwen4-35B-A3B · Fresh')
    assert '600' in page.inner_text('#conditions')
    if source.name=='evidence.html':
        page.select_option('#eligibility','all')
        page.locator('#path-bits button[value="122"]').click()
        assert 'Setting 122 retains 1,320 of 1,339 changes and 1,438 of 1,447 agreements' in page.inner_text('#second-output')
        page.locator('#path-bits button[value="16"]').click()
        assert 'Setting 16 retains 756 of 1,339' in page.inner_text('#second-output')
        page.locator('#path-bits button[value="122"]').click()
    for key,size in [('long','1,598'),('short','370'),('all','2,786')]:
        page.select_option('#eligibility',key)
        assert page.inner_text('#summary')==size+' of 2,786 cases shown'
    page.select_option('#eligibility','yes')
    page.select_option('#model','Qwen4-35B-A3B · Original')
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-digit.png',full_page=True)
    page.select_option('#experiment','Two reads on 918 more')
    page.select_option('#model','Qwen3.5-4B')
    assert '79 × 9 = 711' in page.inner_text('#equations')
    assert '× 714'in page.locator('#conditions tr:last-child').inner_text()
    page.locator('#next').click()
    assert 'row 226' in page.inner_text('#picked')
    page.locator('#prev').click()
    assert 'row 225' in page.inner_text('#picked')
    assert '278 distinct joint equations' in page.inner_text('#note')
    later=page.locator('#conditions tr').filter(has_text='Repeat after = only')
    assert '743' in later.inner_text()
    page.select_option('#model','Qwen3.5-9B-Base')
    assert 'row 225' in page.inner_text('#picked')
    assert '904' in later.inner_text()
    assert '590' in page.locator('#conditions tr').filter(has_text='Repeat at = only').inner_text()
    assert '✓ 711' in page.locator('#conditions tr:last-child').inner_text()
    assert '918' in page.locator('#conditions tr:last-child').inner_text()
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-repeat.png',full_page=True)
    page.select_option('#model','Qwen3.5-4B')
    page.set_viewport_size({'width':370,'height':940})
    page.emulate_media(color_scheme='dark')
    if len(sys.argv)>2:page.screenshot(path=sys.argv[2]+'-mobile.png',full_page=True)
    assert not errors,errors
    browser.close()
