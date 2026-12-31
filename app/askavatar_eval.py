"""AskAvatar retrieval benchmark v1. Python 3.10+, standard library.
python askavatar_eval.py export > questions.jsonl
python askavatar_eval.py score judged.jsonl > report.json
python askavatar_eval.py test

Run each document separately. For every question and config emit one judged JSON line:
{"id":"manual-01","config":"v1","hits":[["a"],[],[],[],[]],"context":["a"],"tokens":481,"ms":12.4}
hits contains five lists of evidence labels in ORIGINAL rank order. context contains all
labels supported by the actual final budgeted text, including neighbors. Use [] for
irrelevant hits. Judge only original text, blind to config. Labels correspond to evidence
keys in export. Freeze acceptable passages before running. Locations are starting points,
not exhaustive. Accept equivalent passages. Split compound claims further before freezing
if partial credit is needed. No credit for topic/heading matches. Use a shared 3000-token
cap and measure retrieval including expansion, excluding query embedding and grading.
Optional boolean abstained on negatives requires a real answerability decision.
NIST source https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf
Manual source Triangle Area SAA Recovery Manual 1.2.2 (2024). Manual numbers are PDF pages.
"""
import json, sys, statistics, math
from pathlib import Path
BENCHMARK_VERSION = 'v1.1'
CONFIGS = ('v1','v2','v2+1','v3','v3+1')
CATEGORIES = ['direct']*6+['semantic']*6+['ambiguous']*5+['multi']*5+['scenario']*5+['negative']*3
DATA = {
'manual': """What are the four dimensions of self-care?|45 spiritual, physical, mental and psychological
What principle underlies the First Step admission?|66 honesty
What does the manual say genuine guilt motivates?|16 change
Which two Step 6 readings should I discuss with my facilitator?|149 SAA Green Book and AA Twelve and Twelve
What should I circle after writing Step 1?|68 personally important words
What does Step 4 say comes between compassion and healing?|106 forgiveness
Why can hating myself after acting out feel reassuring?|16 reassurance that conscience still functions
Why do promises alone fail to settle the issue of control?|66 recurrence despite determined efforts
How does being alone erode hope?|48 isolation amplifies self-criticism
Can I accept something stronger than myself without believing in a deity?|83 greater power distinguished from God
How can looking back more kindly change how I see my past?|106 compassion through forgiveness to acceptance
Why might I resist giving up an old coping behavior?|148 former coping or survival value
What does raising the white flag mean here?|66 surrender and admission of inability to stop
What keeps the cycle going after the last stage?|16 self-loathing becomes another trigger
What does the manual mean by looking after myself?|45 attention to well-being across dimensions
What is the distinction that might sound like splitting hairs?|83 higher power versus universal God
What does it mean to work this step imperfectly each day?|148 Step 6 daily practice gets easier
How does the manual connect recurring behavior with honesty in Step 1?|66 repeated efforts fail|66 admission without excuses
Compare the reading instructions for Steps 1 and 6.|68 three sources several times|149 two sources twice and discuss
How do shame and isolation each reinforce distress?|16 self-loathing triggers repetition|48 isolation magnifies criticism
How do earlier coping tools feature in Steps 4 and 6?|106 flawed tools invite compassion|148 past usefulness makes letting go hard
How do Steps 1 and 2 approach personal limits and belief?|66 admission of powerlessness|83 greater power need not mean a deity
I keep missing commitments and feel exhausted. Which self-care areas should I review?|45 dimensions of well-being
I am an atheist worried that Step 2 requires conversion. What distinction helps?|83 greater power versus God
I am stuck on Step 6. What should I read twice and with whom should I discuss it?|149 readings and facilitator discussion
I avoid meetings when I feel ashamed. Why does the manual recommend going?|48 isolation worsens shame and meetings offer hope
I blame myself for past behavior. What perspective does Step 4 suggest?|106 flawed tools and compassion
What is the manual's official iOS app bundle ID?
How much does the next Raleigh retreat cost in euros?
Which NIST CSF Tier follows Repeatable?""",
'nist': """Name the six CSF Functions.|§2 Govern Identify Protect Detect Respond Recover
What does a Current Profile record?|§3.1 current outcomes and extent of achievement
Which Tier is Repeatable?|§3.2 Tier 3
What is the highest Tier called?|§3.2 Adaptive
What does a Target Profile capture?|§3.1 prioritized desired outcomes
What are Quick-Start Guides for?|§4 concise guidance on specific CSF topics
Where can I find examples of actions that could help meet an outcome?|§4 Implementation Examples
How do I connect an outcome to existing guidance?|§4 Informative References
Does the framework require one company-wide profile?|§3.1 multiple scopes permitted
How can I turn the difference between today and our goals into work?|§3.1 gap assessment and action plan
Can the maturity tiers take over our existing risk process?|§3.2 tiers complement existing methodology
How does leadership direction influence the other five areas?|§2 Govern informs prioritization
Which profile shows where we want to be?|§3.1 Target
When is moving up justified?|§3.2 risk, mandates or cost-benefit rationale
What should we gather before building one of these profiles?|§3.1 example input sources
What comes after we put the plan into practice?|§3.1 update profile
Which activities should always be ready to kick in?|§2 Respond and Recover
How do Current and Target Profiles feed a remediation plan?|§3.1 actual versus desired outcomes|§3.1 analyze gaps and plan actions
Compare the ongoing functions with the incident-triggered ones.|§2 four continuous functions|§2 Respond and Recover readiness
How do references and examples serve different needs?|§4 guidance mappings|§4 possible actions
How can teams use Tiers alongside existing practices and decide to advance?|§3.2 complementary methodology|§3.2 risk or economic justification
How does a team go from defining profile boundaries to collecting inputs?|§3.1 scope and assumptions|§3.1 gather policies and risk information
Our finance team wants its own ransomware profile. Is that scope valid?|§3.1 focused financial systems example
A manager wants short guidance on using the framework. Which resource fits?|§4 Quick-Start Guides
Our board wants to compare today's coverage with future goals. Which artifacts help?|§3.1 Current and Target Profiles
A team wants to wait for an incident before preparing recovery. What does the framework say?|§2 continuous readiness for recovery
A director says every team must reach Tier 4 regardless of cost. How should we decide?|§3.2 conditions for moving higher
What is the mandatory TCP port number required for CSF 2.0 telemetry?
Which vendor won our company's security software contract?
Which recovery handbook readings are recommended for Step 6?"""}
def cases():
    for doc, raw in DATA.items():
        for i,(line,category) in enumerate(zip(raw.splitlines(),CATEGORIES,strict=True),1):
            question,*labels=line.split('|')
            assert len(labels)==(0 if category=='negative' else 2 if category=='multi' else 1)
            yield dict(id=f'{doc}-{i:02}',doc=doc,category=category,question=question,
                       evidence=dict(zip('abcdefghijklmnopqrstuvwxyz',labels)))
GOLD={x['id']:x for x in cases()}
def metrics(r):
    gold=set(GOLD[r['id']]['evidence'])
    hits=r['hits']
    if len(hits)!=5 or any(not isinstance(v,list) or not set(v)<=gold for v in [*hits,r['context']]):
        raise ValueError(r['id']+' invalid labels or rank count')
    if not 0<=r['tokens']<=3000 or not 0<=r['ms']<math.inf: raise ValueError('budget or latency')
    out=dict(tokens=r['tokens'],ms=r['ms'])
    if not gold:
        if 'abstained' in r:
            if type(r['abstained']) is not bool: raise ValueError('abstained must be boolean')
            out['abstention_rate']=int(r['abstained'])
        return out
    seen=set()
    for h in hits: seen.update(h)
    out.update(recall5=len(seen)/len(gold),precision5=sum(bool(h) for h in hits)/5,
               rr5=next((1/i for i,h in enumerate(hits,1) if h),0),
               complete=int(set(r['context'])==gold),coverage=len(set(r['context']))/len(gold))
    return out
def score(rows):
    results={}
    for r in rows:
        key=r['id'],r['config']
        if key in results: raise ValueError(f'duplicate {key}')
        results[key]=metrics(r),r['hits']
    expected={(q,c) for q in GOLD for c in CONFIGS}
    if results.keys()!=expected: raise ValueError(f'expected 300 runs, missing {len(expected-results.keys())}, extra {len(results.keys()-expected)}')
    for q in GOLD:
        for c in ('v2','v3'):
            if results[q,c][1]!=results[q,c+'+1'][1]: raise ValueError(f'{q} inconsistent direct judgments')
    report={}
    for doc in DATA:
        for c in CONFIGS:
            group={q:results[q,c][0] for q,g in GOLD.items() if g['doc']==doc}
            def summarize(items):
                keys=set().union(*items)
                return {k:round(statistics.mean(v[k] for v in items if k in v),5) for k in sorted(keys)}
            neg=[v for v in group.values() if 'complete' not in v]
            if sum('abstention_rate' in v for v in neg) not in (0,3): raise ValueError('partial abstention data')
            report[doc+'/'+c]=dict(overall=summarize(list(group.values())),
                by_category={cat:summarize([v for q,v in group.items() if GOLD[q]['category']==cat]) for cat in sorted(set(CATEGORIES))},
                incomplete=[q for q,v in group.items() if v.get('complete')==0])
    return report
def test():
    rows=[dict(id=q,config=c,hits=[list(g['evidence']),[],[],[],[]],context=list(g['evidence']),ms=1,tokens=50) for q,g in GOLD.items() for c in CONFIGS]
    assert len(score(rows))==10
    r=dict(rows[17*5],hits=[[],['a'],['a'],[],[]])
    m=metrics(r)
    assert (m['recall5'],m['precision5'],m['rr5'],m['complete'])==(.5,.4,.5,1)
    assert 'rr5' not in metrics(rows[-1])
    for invalid in (rows[:-1],rows+rows[:1],[dict(rows[0],tokens=3001)]+rows[1:]):
        try: score(invalid)
        except ValueError: continue
        raise AssertionError
    print('Passed synthetic checks for 60 questions and 300 runs')
if __name__=='__main__':
    match sys.argv[1:]:
        case ['export']:
            for item in GOLD.values(): print(json.dumps(item,ensure_ascii=False))
        case ['score',path]: print(json.dumps(score(map(json.loads,Path(path).read_text().splitlines())),indent=2))
        case ['test']: test()
        case _: print(__doc__)
