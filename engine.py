"""Statistical calculations independent of the user interface."""
import numpy as np
import pandas as pd
from scipy import stats as s
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.power import TTestIndPower, NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

def clean(x):
    return np.asarray(pd.to_numeric(pd.Series(x), errors='coerce').replace([np.inf,-np.inf],np.nan).dropna(),float)

def t_ci(mean,se,df,alpha):
    q=s.t.ppf(1-alpha/2,df); return (mean-q*se,mean+q*se)

def normal_warning(x):
    return ['Normality diagnostic (Shapiro, first 5000): p < .05; inspect distribution.'] if 3<=len(x) and np.ptp(x)>0 and s.shapiro(x[:5000]).pvalue<.05 else []

def run_test(kind, groups, alpha=.05, null=0, expected=None):
    if not 0<alpha<1: raise ValueError('Alpha must lie between 0 and 1.')
    g=[clean(x) for x in groups]; a=g[0]; b=g[1] if len(g)>1 else None
    warnings=['Independence and representative sampling cannot be verified automatically.']
    ci=None; effect=None; label=''; extra=None; df=None
    if kind in ['One-sample t','Independent t','Welch t','Paired t','Mann–Whitney','One-way ANOVA','Two-proportion z'] and any(len(x)<2 for x in g): raise ValueError('Each sample needs at least two valid observations.')
    if kind=='Paired t':
        raw=pd.DataFrame({'a':groups[0],'b':groups[1]}).apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).dropna(); a,b=raw.a.to_numpy(),raw.b.to_numpy(); d=a-b
        if len(d)<2 or d.std(ddof=1)==0: raise ValueError('Need at least two complete pairs with varying differences.')
        r=s.ttest_rel(a,b); df=len(d)-1; se=s.sem(d); effect=d.mean()/d.std(ddof=1); label='Cohen dz'; ci=t_ci(d.mean(),se,df,alpha); warnings+=normal_warning(d)
    elif kind=='One-sample t':
        if a.std(ddof=1)==0: raise ValueError('Sample variance is zero.')
        r=s.ttest_1samp(a,null); df=len(a)-1; effect=(a.mean()-null)/a.std(ddof=1); label='Cohen d'; ci=t_ci(a.mean()-null,s.sem(a),df,alpha); warnings+=normal_warning(a)
    elif kind in ['Independent t','Welch t','Mann–Whitney']:
        if len(g)!=2: raise ValueError('Select exactly two groups.')
        va,vb=a.var(ddof=1),b.var(ddof=1); n,m=len(a),len(b); pooled=((n-1)*va+(m-1)*vb)/(n+m-2)
        if kind=='Mann–Whitney':
            r=s.mannwhitneyu(a,b,alternative='two-sided'); effect=2*r.statistic/(n*m)-1; label='Rank-biserial correlation'; warnings+=['Tests distributional differences, not necessarily medians. No confidence interval implemented for rank effect.']
        else:
            if pooled==0: raise ValueError('Both samples have zero variance.')
            equal=kind=='Independent t'; r=s.ttest_ind(a,b,equal_var=equal); df=n+m-2 if equal else (va/n+vb/m)**2/((va/n)**2/(n-1)+(vb/m)**2/(m-1)); se=np.sqrt(pooled*(1/n+1/m) if equal else va/n+vb/m); ci=t_ci(a.mean()-b.mean(),se,df,alpha); effect=(a.mean()-b.mean())/np.sqrt(pooled); label='Cohen d (pooled SD)'; warnings+=normal_warning(a)+normal_warning(b)
            if s.levene(a,b).pvalue<.05: warnings+=['Unequal variance detected; prefer Welch over pooled t.']
    elif kind=='Two-proportion z':
        if len(g)!=2 or any(not np.isin(x,[0,1]).all() for x in g): raise ValueError('Two samples of binary 0/1 values required.')
        counts=[a.sum(),b.sum()]; ns=[len(a),len(b)]; p=sum(counts)/sum(ns)
        if p in [0,1]: raise ValueError('Pooled proportion is degenerate.')
        r=proportions_ztest(counts,ns); effect=a.mean()-b.mean(); label='Risk difference'; ci=confint_proportions_2indep(*[counts[0],ns[0],counts[1],ns[1]],method='newcomb',compare='diff',alpha=alpha)
        if min(p*min(ns),(1-p)*min(ns))<5: warnings+=['Small expected counts; normal approximation may be unreliable.']
    elif kind=='Chi-square goodness of fit':
        if len(a)<2 or np.any(a<0) or a.sum()==0 or np.any(a%1): raise ValueError('Provide at least two nonnegative integer counts.')
        e=np.repeat(a.sum()/len(a),len(a)) if expected is None else np.asarray(expected,float)
        if len(e)!=len(a) or np.any(e<=0) or not np.isclose(e.sum(),a.sum()): raise ValueError('Expected counts must be positive and sum to observed total.')
        r=s.chisquare(a,e); df=len(a)-1; effect=np.sqrt(r.statistic/a.sum()); label='Cohen w'; warnings+=['Small expected counts (<5).'] if min(e)<5 else []
    elif kind=='Chi-square independence':
        table=np.asarray(groups,float)
        if table.ndim!=2 or min(table.shape)<2 or np.any(table<0) or np.any(table%1) or np.any(table.sum(0)==0) or np.any(table.sum(1)==0): raise ValueError('Need a valid contingency table with nonempty margins.')
        stat,p,df,e=s.chi2_contingency(table,correction=False); r=(stat,p); effect=np.sqrt(stat/(table.sum()*min(np.array(table.shape)-1))); label='Cramér V'; warnings+=['Small expected counts (<5); asymptotic test may be unreliable.'] if e.min()<5 else []
    elif kind=='One-way ANOVA':
        if len(g)<2 or any(len(x)<2 for x in g): raise ValueError('At least two groups with two observations each.')
        allx=np.concatenate(g); ss=sum(len(x)*(x.mean()-allx.mean())**2 for x in g); total=((allx-allx.mean())**2).sum(); within=total-ss
        if within<=1e-12: raise ValueError('Residual variance is zero.')
        r=s.f_oneway(*g); effect=ss/total; label='Eta squared'; df=(len(g)-1,len(allx)-len(g)); extra=pd.DataFrame(pairwise_tukeyhsd(allx,np.repeat(np.arange(len(g)),[len(x) for x in g]),alpha=alpha).summary().data[1:],columns=['group1','group2','meandiff','p-adj','lower','upper','reject']); warnings+=sum([normal_warning(x) for x in g],[])
        if s.levene(*g).pvalue<.05: warnings+=['Unequal variances; classical ANOVA and Tukey may be unreliable.']
    else: raise ValueError('Unknown test')
    stat,p=map(float,r[:2]);
    if not np.isfinite(stat) or not np.isfinite(p): raise ValueError('Test is undefined for these data.')
    return dict(test=kind,statistic=stat,p_value=p,df=df,effect=float(effect),effect_label=label,ci=ci,warnings=warnings,conclusion='Reject the null hypothesis' if p<alpha else 'Fail to reject the null hypothesis',posthoc=extra)

def factorial(df,metric,factor1,factor2):
    d=df[[metric,factor1,factor2]].copy(); d.columns=['y','a','b']; d['y']=pd.to_numeric(d.y,errors='coerce').replace([np.inf,-np.inf],np.nan); d=d.dropna(); d['a']=d.a.astype(str); d['b']=d.b.astype(str)
    counts=pd.crosstab(d.a,d.b)
    if min(counts.shape)<2 or counts.min().min()<2: raise ValueError('Need two levels per factor and at least two observations in every cell.')
    model=ols('y ~ C(a, Sum)*C(b, Sum)',d).fit(); result=anova_lm(model,typ=3).drop(index='Intercept'); residual=result.loc['Residual','sum_sq'];
    if residual<=1e-12: raise ValueError('Residual variance is zero.')
    result['partial_eta_squared']=result.sum_sq/(result.sum_sq+residual); result.loc['Residual','partial_eta_squared']=np.nan
    w=normal_warning(model.resid.to_numpy()); cells=[x.y.to_numpy() for _,x in d.groupby(['a','b'])];
    if s.levene(*cells).pvalue<.05: w+=['Unequal cell variances.']
    if counts.to_numpy().min()!=counts.to_numpy().max(): w+=['Unbalanced design: Type III sums of squares with sum contrasts; interpret interaction first.']
    return result,w

def simulate(n=30,reps=10000,alpha=.05,delta=.5,seed=42):
    rng=np.random.default_rng(seed); a=rng.normal(size=(reps,n)); b=rng.normal(size=(reps,n)); p=s.ttest_ind(a,b,axis=1,equal_var=False).pvalue; p_alt=s.ttest_ind(a,b+delta,axis=1,equal_var=False).pvalue
    return p,float((p<alpha).mean()),float((p_alt>=alpha).mean())
