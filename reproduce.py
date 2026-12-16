"""Re-run all seven scientific checks from a fresh directory, preserving references."""
from pathlib import Path
import os, hashlib, json, shutil, subprocess, sys, tempfile, math
root=Path(__file__).resolve().parent
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equal(a[t],b[t]) for t in a if t not in ('python','numpy'))
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,float) and isinstance(b,float):
        return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10)
    return a==b

def main():
    if not __debug__: raise ValueError('Do not disable assertions.')
    manifest=root/'SHA256SUMS.txt'
    if manifest.exists():
        for line in manifest.read_text(encoding='utf8').splitlines():
            expected,name=line.split('  ',1)
            if digest(root/name)!=expected: raise ValueError('Digest mismatch for '+name)
    programs=["boundary","upper","overlap","flat","gram","ibp","stein"]
    report={}
    with tempfile.TemporaryDirectory(prefix='spectrum_recheck_') as tmp:
        d=Path(tmp)
        for s in programs:
            f=root/(s+'_check.py')
            shutil.copyfile(f,d/f.name)
        for s in programs:
            run=subprocess.run([sys.executable,'-B',s+'_check.py'],cwd=d,
                               capture_output=True,text=True,encoding='utf8',env=dict(os.environ,PYTHONIOENCODING='utf-8'),timeout=360)
            if run.returncode!=0: raise RuntimeError(run.stdout+run.stderr)
            f=s+'.json'
            a,b=[json.loads((p/f).read_text(encoding='utf8')) for p in (root,d)]
            ok=equal(a,b)
            report[s]=dict(exit_code=run.returncode,within_tolerance=ok,
                           byte_identical=digest(root/f)==digest(d/f))
            if not ok: raise ValueError('Reference comparison failed for '+f)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
