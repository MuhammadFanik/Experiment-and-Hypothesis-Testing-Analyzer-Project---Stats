# Hand calculations before library calls
All examples use four to eight rows (or eight observations total), alpha .05, two-sided when relevant. Tiny samples illustrate arithmetic, not reliable production inference.

## 1. One-sample t
Values 8,9,10,11,12,13,14,15; null mean 10. Mean 11.5; sample variance 6; SE = sqrt(6/8)=0.866; t=1.732, df=7. Use t distribution for p.

## 2. Independent t and Welch
A=[4,5,6,7], B=[7,8,9,10]. Means 5.5,8.5; both variances 5/3; pooled variance 5/3; SE=sqrt((5/3)(1/4+1/4))=0.913; t=-3.286, df=6. Welch uses SE=sqrt(sA²/nA+sB²/nB) and Satterthwaite df; here the same.

## 3. Paired t
Before=[4,5,6,7], after=[5,7,7,10]. Differences after-before=[1,2,1,3]; mean 1.75; variance 11/12; SE=sqrt((11/12)/4)=0.479; t=3.656, df=3. Preserve pairing.

## 4. Two-proportion z
A=[1,1,1,0], B=[1,0,0,0]. Rates .75,.25; pooled rate .5; SE=sqrt(.5*.5*(1/4+1/4))=.354; z=1.414. Expected counts are too small for reliable inference here.

## 5. Chi-square goodness of fit
Eight categorical observations A,A,A,A,B,B,C,D. Counts 4,2,1,1; equal expectations 2,2,2,2. Contributions 2,0,.5,.5; chi-square=3, df=3. Small expected counts warning applies.

## 6. Chi-square independence
Eight records form a 2x2 table [[3,1],[1,3]]. All expected counts 2; four contributions .5; chi-square=2, df=1 (without Yates correction). Small counts warning applies.

## 7. One-way ANOVA
A=[2,4,6], B=[5,7,9], C=[8,10]. Grand mean=6.375. Group means 4,7,9. Between SS=3*(4-6.375)^2+3*(7-6.375)^2+2*(9-6.375)^2=31.875; within SS=8+8+2=18. F=(31.875/2)/(18/5)=4.4271, df=(2,5). Tukey adjusts pairwise comparisons.

## 8. Two-way ANOVA (balanced 2x2)
Cells A1B1=[2,4], A1B2=[4,6], A2B1=[6,8], A2B2=[10,12]. Grand mean 6.5; A means 4,9; B means 5,8; cell means 3,5,7,11. SS_A=50, SS_B=18, SS_interaction=2, SS_error=8. Each term df=1; residual df=4; MSE=2; F values 25,9,1. Interaction is the difference of differences.

## 9. Mann–Whitney
A=[1,2,3,4], B=[5,6,7,8]. A rank sum=10; U_A=10-4*5/2=0. Rank-biserial=2*0/16-1=-1. Exact two-sided p=2/70=.02857 without ties.
