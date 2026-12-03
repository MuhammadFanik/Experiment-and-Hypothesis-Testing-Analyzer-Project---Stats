import numpy as np
import pandas as pd
import pytest
from scipy import stats
from engine import run_test, factorial, simulate
from datasets import synthetic
@pytest.mark.parametrize('kind,groups,stat',[
('One-sample t',[[8,9,10,11,12,13,14,15]],1.7320508075688772),
('Independent t',[[4,5,6,7],[7,8,9,10]],-3.286335345),
('Welch t',[[4,5,6,7],[7,8,9,10]],-3.286335345),
('Paired t',[[5,7,7,10],[4,5,6,7]],3.655630775),
('Two-proportion z',[[1,1,1,0],[1,0,0,0]],1.414213562),
('Chi-square goodness of fit',[[4,2,1,1]],3),
('Chi-square independence',[[3,1],[1,3]],2),
('Mann–Whitney',[[1,2,3,4],[5,6,7,8]],0),
('One-way ANOVA',[[2,4,6],[5,7,9],[8,10]],4.427083333)])
def test_manual(kind,groups,stat):
    r=run_test(kind,groups,null=10); assert r['statistic']==pytest.approx(stat,rel=1e-5); assert 0<=r['p_value']<=1

def test_factorial():
    d=pd.DataFrame({'y':[2,4,4,6,6,8,10,12],'a':['1']*4+['2']*4,'b':['1','1','2','2']*2}); r,_=factorial(d,'y','a','b'); assert list(r.F.iloc[:3])==pytest.approx([25,9,1])
def test_simulation():
    _,fp,beta=simulate(); assert .04<fp<.06; assert 0<beta<1

def test_synthetic():
    d=synthetic(); assert len(d)==800; assert d.groupby('group').size().tolist()==[400,400]; assert set(d.converted)=={0,1}

def test_invalid():
    with pytest.raises(ValueError): run_test('Two-proportion z',[[0,2],[0,1]])

def test_paired_missing():
    r=run_test('Paired t',[pd.Series([1,np.nan,4,8]),pd.Series([0,2,2,4])]); assert r['df']==2
