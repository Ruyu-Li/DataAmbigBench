import argparse, json, os, tempfile
from pathlib import Path
from unittest.mock import patch
import providers as p, batch, lab

def main():
    configs=json.loads((batch.ROOT/'models.json').read_text())
    for c in configs:
        path,b=p.build_request(c,'SYSTEM','QUERY',3000)
        assert c['id'] in path or b.get('model')==c['id']
        if c['id']=='gpt-5-mini':assert 'temperature' not in b and b['max_completion_tokens']==3000
    g=p.normalize({'provider':'gemini'},{'candidates':[{'content':{'parts':[{'text':'hidden','thought':True},{'text':'{}'}]},'finishReason':'MAX_TOKENS'}], 'usageMetadata':{'promptTokenCount':3,'candidatesTokenCount':4,'thoughtsTokenCount':2,'totalTokenCount':9},'modelVersion':'snapshot'})
    assert g['raw']=='{}' and g['usage']['completion_tokens']==6 and g['finish_reason']=='length'
    a=p.normalize({'provider':'anthropic'},{'content':[{'type':'thinking','thinking':'x'},{'type':'text','text':'{}'}], 'usage':{'input_tokens':3,'cache_read_input_tokens':2,'output_tokens':4},'stop_reason':'max_tokens','model':'snap'})
    assert a['usage']['total_tokens']==9 and a['raw']=='{}'
    with batch.retail_patch():
        assert lab.paper.ans_relaxed('Year 2010-2011',{'conditions':{'Unit':'by year-sheet'},'answer':'Year 2010-2011'},'retail')
        assert not lab.paper.ans_relaxed('2010',{'conditions':{'Unit':'by year-sheet'},'answer':'Year 2010-2011'},'retail')
        assert not lab.paper.ans_relaxed('Year 2009-2010',{'conditions':{'Unit':'by year-sheet'},'answer':'Year 2010-2011'},'retail')
    data,audit=batch.validate_data();assert len(data)==7
    c={**configs[0],'datasets':['sec']}; sample={'sec':data['sec'][:1]}
    fake={'raw':'{}','usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2},'elapsed_ms':5,'actual_model':'test-snapshot','finish_reason':'stop'}
    with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'OPENAI_API_KEY':'test'}),patch.object(p,'list_models',return_value=[c['id']]),patch.object(p,'complete',return_value=fake) as call:
        args=argparse.Namespace(base=Path(d),calls=0,max_calls=10)
        batch.run_model(c,sample,args); n=call.call_count;assert n==5
        batch.run_model(c,sample,args);assert call.call_count==n
        changed={**c,'temperature':0.5}
        try:batch.run_model(changed,sample,args);raise AssertionError('Manifest mutation accepted')
        except ValueError:pass
    print('PASS: native request/response mappings, reasoning/cache tokens, retail regression, 7x200 audit, resume, config guard. No live API calls.')
if __name__=='__main__':main()
