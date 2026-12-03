import json
from pathlib import Path
models=[]
def add(id,provider,key,base,**kw):
    models.append(dict(id=id,provider=provider,key_env=key,base_url=base,enabled=True,temperature=0,**kw))
add('gpt-4.1-mini','openai','OPENAI_API_KEY','https://api.openai.com/v1')
add('gpt-5-mini','openai','OPENAI_API_KEY','https://api.openai.com/v1',token_parameter='max_completion_tokens',extra_payload={'reasoning_effort':'minimal'})
models[-1]['temperature']=None
for id in ['gemini-3.1-flash-lite','gemini-3.5-flash-lite']:
    add(id,'gemini','GEMINI_API_KEY','https://generativelanguage.googleapis.com/v1beta')
for id in ['claude-haiku-4-5-20251001','claude-haiku-5-5','claude-sonnet-5']:
    add(id,'anthropic','ANTHROPIC_API_KEY','https://api.anthropic.com/v1')
    if id!='claude-haiku-4-5-20251001':models[-1]['temperature']=None
add('deepseek-v4-flash','deepseek','DEEPSEEK_API_KEY','https://api.deepseek.com',
    base_env='DEEPSEEK_BASE_URL',allow_unlisted=True,datasets=['nyc311'],extra_payload={'thinking':{'type':'disabled'}})
Path(__file__).with_name('models.json').write_text(json.dumps(models,indent=2))
