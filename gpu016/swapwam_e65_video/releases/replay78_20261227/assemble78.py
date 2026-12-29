from pathlib import Path
import shutil,sys,subprocess,hashlib
assert __debug__
r=Path(__file__).resolve().parent
d=Path(sys.argv[1]).resolve()
subprocess.run([sys.executable,'-Bu',str(r/'build78.py'),str(d)],check=True)
for f in ['limited_choice.py','test_limit.py','bounded78.py','limit.md','choice78.py','test_choice.py','feedback78.py','extra78.py','extension.md','terrain/echo_stream.py','test78.py']:
    shutil.copyfile(r/f,d/Path(f).name)
for data in ['limit/bound.sha','pilot/run.sha','plus/delta.sha','choices/choice.sha']:
    for line in (r/data).read_text().splitlines():
        h,n=line.split('  ')
        assert hashlib.sha256((d/n).read_bytes()).hexdigest()==h,n
(d/'history').symlink_to(r/'history')
print('Gymnasium interface ready',d)
