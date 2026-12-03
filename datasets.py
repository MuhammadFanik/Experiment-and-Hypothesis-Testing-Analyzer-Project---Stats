from pathlib import Path
import io, zipfile, urllib.request
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent
URL='https://archive.ics.uci.edu/static/public/222/bank+marketing.zip'
def synthetic():
    rng=np.random.default_rng(42); n=800; group=np.repeat(['Control','Treatment'],n//2); t=(group=='Treatment').astype(int); channel=rng.choice(['Web','Mobile'],n); before=rng.normal(50,10,n)
    return pd.DataFrame({'id':np.arange(n),'group':group,'channel':channel,'before':before,'after':before+3*t+rng.normal(0,5,n),'revenue':rng.normal(50+5*t+2*(channel=='Mobile'),10,n),'converted':rng.binomial(1,.20+.08*t),'segment':rng.choice(['A','B','C'],n)})
def bank():
    path=ROOT/'data'/'bank-full.csv'
    if path.exists(): return pd.read_csv(path,sep=';')
    def locate(z):
        for name in z.namelist():
            if name.split('/')[-1]=='bank-full.csv': return z.read(name)
        for name in z.namelist():
            if name.endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(z.read(name))) as inner:
                    found=locate(inner)
                    if found is not None: return found
    with urllib.request.urlopen(URL,timeout=25) as r: raw=r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z: content=locate(z)
    if content is None: raise ValueError('bank-full.csv missing from archive')
    return pd.read_csv(io.BytesIO(content),sep=';')
if __name__=='__main__':
    synthetic().to_csv(ROOT/'data'/'synthetic.csv',index=False)
    bank().to_csv(ROOT/'data'/'bank-full.csv',sep=';',index=False)
