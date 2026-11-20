from inspect_data import load
import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
d=load(); models=[c for c in d if c+'|total_cost' in d]
o={'shape':list(d.shape),'sample_id_duplicates':int(d.sample_id.duplicated().sum()),'prompt_duplicates':int(d.prompt.astype(str).duplicated().sum()),'tasks':d.eval_name.value_counts().to_dict(),'models':{}}
for m in models:
 q=pd.to_numeric(d[m],errors='coerce');c=d[m+'|total_cost']
 o['models'][m]={'invalid_quality':int(q.isna().sum()),'quality_values':q.value_counts().to_dict(),'mean_quality':float(q.mean()),'mean_cost':float(c.mean()),'invalid_cost':int((~np.isfinite(c)|(c<0)).sum()),'zero_cost':int((c==0).sum())}
o['prompt_type']=str(type(d.prompt.iloc[0]));o['prompt_example']=str(d.prompt.iloc[0])[:500]
Path('data/routerbench/audit.json').write_text(json.dumps(o,indent=2))
print(json.dumps(o,indent=2))
