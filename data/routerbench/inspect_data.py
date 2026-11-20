import pickle,importlib,json
from pathlib import Path
ALLOWED={'numpy':['dtype','ndarray'],'numpy.core.numeric':['_frombuffer'],'numpy.core.multiarray':['_reconstruct'],'pandas.core.internals.managers':['BlockManager'],'pandas.core.frame':['DataFrame'],'pandas._libs.internals':['_unpickle_block'],'pandas.core.indexes.base':['_new_Index','Index'],'pandas.core.indexes.range':['RangeIndex'],'builtins':['slice']}
class RestrictedUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  if name not in ALLOWED.get(module,[]):raise pickle.UnpicklingError((module,name))
  return getattr(importlib.import_module(module),name)
def load():
 with open(Path(__file__).parent/'routerbench_0shot.pkl','rb') as f:return RestrictedUnpickler(f).load()
if __name__=='__main__':
 d=load();print('shape',d.shape);print('columns',list(d.columns));print(d.dtypes.to_string());print(d.head(1).to_string()[:5000]);print('missing',d.isna().sum().to_dict())
