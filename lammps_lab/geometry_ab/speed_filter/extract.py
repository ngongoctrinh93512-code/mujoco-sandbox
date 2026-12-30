"""Run on Linux with the V6 archive as argument. Emit per-grain speeds, using only temporary simulation files."""
import sys
import base64
import zlib
import struct
from pathlib import Path

base=Path(sys.argv[1]).resolve()
script=base/"compare_contacts.py"
src=script.read_text(encoding="utf8")
assert src.count("  print(json.dumps(res),flush=True)")==1
src=src.replace("  print(json.dumps(res),flush=True)","  return res")
mark="   mass=sum(w for v,w in seq)"
assert src.count(mark)==1
src=src.replace(mark,'''   assert len(set(w for v,w in seq))==1
   buf=struct.pack("<%dd" % len(seq),*(v for v,w in seq))
   res[mode+"_speeds"]=base64.b64encode(zlib.compress(buf)).decode()
'''+mark)
assert src.count("  list(pool.map(")==1
src=src.replace("  list(pool.map(","  rows=list(pool.map(")
src+="\nprint(json.dumps(rows))\n"
exec(compile(src,str(script),"exec"),dict(__file__=str(script),struct=struct,base64=base64,zlib=zlib))
