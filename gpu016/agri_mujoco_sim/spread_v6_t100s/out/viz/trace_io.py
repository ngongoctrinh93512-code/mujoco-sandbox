from pathlib import Path
import json
def save(path,obj,prefix=''):
 path=Path(path);tmp=path.with_suffix('.partial')
 tmp.write_text(prefix+json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+(';' if prefix else ''));tmp.replace(path)
