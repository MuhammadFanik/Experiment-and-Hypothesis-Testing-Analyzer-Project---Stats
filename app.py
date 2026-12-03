import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.power import TTestIndPower, NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.multitest import multipletests
from engine import run_test, factorial, simulate, clean
from datasets import synthetic, bank
st.set_page_config(page_title='Experiment Lab',page_icon='📊',layout='wide')
st.title('Experiment Lab | Statistical Decision Intelligence')
st.caption('Explore data • choose defensible tests • quantify uncertainty • plan experiments')
@st.cache_data
def load_bank(): return bank()
source=st.sidebar.radio('Dataset',['Synthetic randomized experiment','UCI Bank Marketing','Upload CSV'])
try:
    if source=='Synthetic randomized experiment': data=synthetic(); st.sidebar.caption('Known population effects: +5 revenue, +8 percentage points conversion; treatment adds +3 to paired change.')
    elif source=='UCI Bank Marketing': data=load_bank(); st.sidebar.warning('Observational campaign records, not randomized. Associations are not causal.')
    else:
        f=st.sidebar.file_uploader('CSV',type='csv')
        data=pd.read_csv(f,sep=None,engine='python') if f else None
except Exception as e: st.sidebar.error(f'Dataset unavailable: {e}. Download bank-full.csv from UCI and upload it.'); data=None
alpha=st.sidebar.slider('Significance level',.01,.10,.05,.01)
page=st.sidebar.radio('Workspace',['Overview & EDA','Hypothesis tests','Power & MDE','Simulation lab','Multiple testing','Manual calculations'])
if data is not None:
    data.columns=data.columns.astype(str); numeric=list(data.select_dtypes(include='number').columns); categorical=[c for c in data if c not in numeric or data[c].nunique()<=12]
else: numeric=[]; categorical=[]
def plot(fig): st.pyplot(fig); plt.close(fig)
def show(r):
    a,b,c=st.columns(3); a.metric('Statistic',f"{r['statistic']:.4g}"); b.metric('p-value',f"{r['p_value']:.4g}"); c.metric(r['effect_label'],f"{r['effect']:.4g}")
    st.subheader(r['conclusion']); st.write('At the selected alpha, the data provide '+('evidence against the specified null.' if r['p_value']<alpha else 'insufficient evidence against the specified null; this does not establish equality.'))
    if r['ci'] is not None: st.write(f"{100*(1-alpha):.0f}% confidence interval for signed difference: {r['ci'][0]:.4g} to {r['ci'][1]:.4g}")
    else: st.caption('Confidence interval not implemented for this effect; no interval is fabricated.')
    if r['df'] is not None: st.write('Degrees of freedom:',r['df'])
    for w in r['warnings']: st.warning(w)
    if r['posthoc'] is not None: st.subheader('Tukey HSD (group indices in displayed order)'); st.dataframe(r['posthoc'])
    st.download_button('Export test summary',pd.DataFrame([{k:v for k,v in r.items() if k!='posthoc'}]).to_csv(index=False),'test_result.csv','text/csv')
if page=='Overview & EDA':
    if data is None: st.info('Choose or upload a dataset.'); st.stop()
    a,b,c=st.columns(3); a.metric('Rows',len(data)); b.metric('Columns',len(data.columns)); c.metric('Missing cells',int(data.isna().sum().sum())); st.dataframe(data.head(100))
    st.subheader('Variable audit'); st.dataframe(pd.DataFrame({'dtype':data.dtypes.astype(str),'unique':data.nunique(),'missing':data.isna().sum(),'suggested type':['binary' if data[c].nunique()==2 else 'categorical' if c not in numeric else 'numeric (verify discrete/continuous)' for c in data]}))
    col=st.selectbox('Explore variable',list(data.columns)); st.dataframe(data[col].value_counts(dropna=False).head(50).rename('frequency'))
    if col in numeric:
        x=clean(data[col]);
        if len(x):
            fig,ax=plt.subplots(); ax.hist(x,bins=30); ax.set_xlabel(col); plot(fig); fig,ax=plt.subplots(); ax.boxplot(x,vert=False); plot(fig); q1,q3=np.quantile(x,[.25,.75]); st.write('IQR flagged observations:',int(((x<q1-1.5*(q3-q1))|(x>q3+1.5*(q3-q1))).sum())); st.dataframe(pd.Series(x).describe())
    if len(numeric)>1:
        st.subheader('Pearson correlation'); st.dataframe(data[numeric].corr())
    st.warning('Sampling bias audit: confirm target population, recruitment, missingness, repeated users and assignment mechanism. These cannot be inferred from a CSV.')
elif page=='Hypothesis tests':
    if data is None: st.info('Choose or upload a dataset.'); st.stop()
    design=st.selectbox('Research question / design',['One numeric sample vs benchmark','Two independent groups','Paired measurements (same row = same subject)','Three or more independent groups','Binary outcome across two groups','Categorical distribution vs expected counts','Association between two categorical variables','Numeric outcome across two factors'])
    try:
        if design=='One numeric sample vs benchmark':
            metric=st.selectbox('Metric',numeric); null=st.number_input('Null mean',value=50.); kind='One-sample t'; args=[data[metric]]; why='Compare a sample mean against a fixed benchmark.'
        elif design in ['Two independent groups','Three or more independent groups','Binary outcome across two groups']:
            metric=st.selectbox('Metric',list(data.columns) if design.startswith('Binary') else numeric); group=st.selectbox('Grouping column',[c for c in categorical if c!=metric]); levels=list(data[group].dropna().unique()); chosen=st.multiselect('Groups (first minus second for two groups)',levels,default=levels[:3 if design.startswith('Three') else 2]);
            if len(chosen)<2 or (design.startswith('Three') and len(chosen)<3) or (not design.startswith('Three') and len(chosen)!=2): st.info('Select the required number of groups.'); st.stop()
            args=[data.loc[data[group]==v,metric] for v in chosen]; st.write('Group order:',chosen); null=0
            if design.startswith('Binary'):
                outcomes=list(data[metric].dropna().unique());
                if len(outcomes)!=2: raise ValueError('Choose a binary outcome.')
                event=st.selectbox('Success value',outcomes); args=[x.dropna().eq(event).astype(int) for x in args]; kind='Two-proportion z'; why='Compare independent success rates.'
            elif design.startswith('Three'): kind='One-way ANOVA'; why='Test whether at least one group mean differs.'
            else:
                kind=st.selectbox('Recommended: Welch t (override when justified)',['Welch t','Independent t','Mann–Whitney']); why='Welch compares means without requiring equal variance; Mann–Whitney compares ranks when a distributional hypothesis is appropriate.'
        elif design.startswith('Paired'):
            a=st.selectbox('First measurement',numeric); b=st.selectbox('Second measurement',[c for c in numeric if c!=a]); args=[data[a],data[b]]; kind='Paired t'; null=0; why='Test the mean within-subject difference (first minus second).'
        elif design.startswith('Categorical distribution'):
            col=st.selectbox('Category',categorical); counts=data[col].value_counts(); st.dataframe(counts); args=[counts.to_numpy()]; kind='Chi-square goodness of fit'; null=0; why='Compare observed counts to a prespecified distribution.'; raw=st.text_input('Expected proportions in displayed order (blank = equal)'); expected=None if not raw.strip() else np.array([float(x) for x in raw.split(',')])*counts.sum()
        elif design.startswith('Association'):
            a=st.selectbox('First category',categorical); b=st.selectbox('Second category',[c for c in categorical if c!=a]); table=pd.crosstab(data[a],data[b]); st.dataframe(table); args=table.to_numpy(); kind='Chi-square independence'; null=0; why='Test whether categorical variables are associated.'
        else:
            metric=st.selectbox('Metric',numeric); a=st.selectbox('Factor A',[c for c in categorical if c!=metric]); b=st.selectbox('Factor B',[c for c in categorical if c not in [a,metric]]); st.write('Two-way ANOVA: tests both main effects and interaction.');
            if st.button('Run factorial ANOVA'):
                result,w=factorial(data,metric,a,b); st.dataframe(result); st.write('Interpret interaction first; each p-value refers to its own null. Partial eta squared measures term-specific effect.'); st.warning('Independence and sampling must be verified externally. Confidence intervals not implemented for factorial effects.');
                for item in w: st.warning(item)
                st.download_button('Export ANOVA',result.to_csv(),'anova.csv')
            st.stop()
        st.info(f'{kind}: {why}'); st.caption('Two-sided tests where applicable. Missing/nonfinite numeric values are excluded; paired rows are removed together.')
        if st.button('Run statistical test',type='primary'): show(run_test(kind,args,alpha,null,expected if kind=='Chi-square goodness of fit' else None))
    except Exception as e: st.error(str(e))
elif page=='Power & MDE':
    st.subheader('Equal allocation, two-sided independent groups'); mode=st.radio('Outcome',['Continuous','Binary']); target=st.slider('Target power',.5,.99,.8,.01); n=st.number_input('Available sample per group',min_value=2,max_value=1000000,value=400)
    if mode=='Continuous':
        sd=st.number_input('Assumed population SD',min_value=.001,value=10.); delta=st.number_input('Target absolute mean difference',min_value=.001,value=2.); es=delta/sd; solver=TTestIndPower(); mde=solver.solve_power(nobs1=n,alpha=alpha,power=target)*sd
    else:
        base=st.slider('Baseline success rate',.01,.98,.20); alt=st.slider('Treatment success rate',.01,.99,.28); es=abs(proportion_effectsize(alt,base)); solver=NormalIndPower(); h=solver.solve_power(nobs1=n,alpha=alpha,power=target); angle=np.arcsin(np.sqrt(base))+h/2; mde=np.sin(angle)**2-base if angle<=np.pi/2 else None
    if es>0:
        required=int(np.ceil(solver.solve_power(effect_size=es,alpha=alpha,power=target))); st.metric('Required sample per group',required); st.metric('MDE at available sample (upward effect)',f'{mde:.4g}' if mde is not None else 'Not attainable'); st.metric('Power at available sample',f'{solver.power(es,n,alpha):.1%}'); sizes=np.unique(np.maximum(2,np.geomspace(2,max(10,required*2),100).astype(int))); st.line_chart(pd.DataFrame({'power':[solver.power(es,int(k),alpha) for k in sizes]},index=sizes)); st.caption('Binary calculation uses Cohen h normal approximation; continuous uses standardized mean difference. No attrition or clustering adjustment.')
    else: st.warning('Choose a nonzero effect.')
elif page=='Simulation lab':
    n=st.slider('Sample size per group',5,150,30); delta=st.slider('True standardized treatment effect',.0,1.,.5,.05); seed=st.number_input('Random seed',0,100000,42)
    if st.button('Run 10,000 A/A and A/B simulations'):
        p,fp,beta=simulate(n,10000,alpha,delta,int(seed)); a,b,c=st.columns(3); a.metric('Type I error',f'{fp:.2%}'); b.metric('Type II error',f'{beta:.2%}' if delta else 'N/A (null true)'); c.metric('Empirical power',f'{1-beta:.2%}' if delta else 'N/A (null true)'); fig,ax=plt.subplots(); ax.hist(p,bins=20); ax.axvline(alpha,color='red'); ax.set_xlabel('A/A p-values'); plot(fig); st.caption('A/A has true zero effect; A/B uses the selected true effect. Monte Carlo estimates vary.')
    rng=np.random.default_rng(int(seed)); x=rng.exponential(size=(3000,n)); st.subheader('CLT: sampling means of exponential observations'); fig,ax=plt.subplots(); ax.hist(x.mean(1),bins=35,density=True); plot(fig); st.subheader('LLN: cumulative average converges to population mean 1'); seq=rng.exponential(size=3000); st.line_chart(pd.DataFrame({'running mean':seq.cumsum()/np.arange(1,3001),'population mean':1.}))
elif page=='Multiple testing':
    raw=st.text_area('Comma-separated p-values','0.001, 0.015, 0.03, 0.07, 0.4'); method=st.selectbox('Correction',['holm','bonferroni','fdr_bh']);
    try:
        p=np.array([float(x) for x in raw.split(',')]);
        if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all(): raise ValueError('P-values must be finite and between 0 and 1.')
        reject,adj,*_=multipletests(p,alpha=alpha,method=method); st.dataframe(pd.DataFrame({'raw p':p,'adjusted p':adj,'reject':reject})); st.caption('Holm/Bonferroni control familywise error; BH controls FDR under independence or suitable positive dependence.')
    except Exception as e: st.error(str(e))
else:
    from pathlib import Path
    st.markdown((Path(__file__).parent/'MANUAL.md').read_text())
