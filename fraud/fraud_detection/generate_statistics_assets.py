"""Generate the statistical result tables and chart images for the project."""
import os
import pandas as pd
import matplotlib.pyplot as plt
from modules.statistical_analysis import run_statistical_analysis

ROOT=os.path.dirname(__file__)
REPORTS=os.path.join(ROOT,'reports')
FIG=os.path.join(REPORTS,'figures')
os.makedirs(FIG,exist_ok=True)
results=run_statistical_analysis()
results['descriptive'].to_csv(os.path.join(REPORTS,'descriptive_statistics.csv'))
results['welch'].to_csv(os.path.join(REPORTS,'welch_t_test_results.csv'),index=False)
results['chi_square'].to_csv(os.path.join(REPORTS,'chi_square_results.csv'),index=False)

# Welch t-test: genuine and fraud means
w=results['welch']
fig,ax=plt.subplots(figsize=(12,6))
x=range(len(w)); width=.36
ax.bar([i-width/2 for i in x],w['genuine_mean'],width,label='Genuine')
ax.bar([i+width/2 for i in x],w['fraud_mean'],width,label='Fraud')
ax.set_xticks(list(x)); ax.set_xticklabels(w['feature'],rotation=25,ha='right')
ax.set_ylabel('Mean value'); ax.set_title("Welch's T-Test: Genuine vs Fraud Means")
ax.legend(); ax.grid(axis='y',alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG,'15_welch_t_test_means.png'),dpi=180); plt.close(fig)

# Welch p-values and decisions
fig,ax=plt.subplots(figsize=(10,5))
vals=-__import__('numpy').log10(w['p_value'].clip(lower=1e-300))
ax.bar(w['feature'],vals)
ax.axhline(-__import__('numpy').log10(.05),linestyle='--',label='p = 0.05 threshold')
ax.set_ylabel('-log10(p-value)'); ax.set_title("Welch T-Test Significance by Feature")
ax.tick_params(axis='x',rotation=25); ax.legend(); ax.grid(axis='y',alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG,'16_welch_t_test_pvalues.png'),dpi=180); plt.close(fig)

# Chi-square statistics and decisions
c=results['chi_square']
fig,ax=plt.subplots(figsize=(9,5))
bars=ax.bar(c['feature'],c['chi_square_statistic'])
for bar,decision in zip(bars,c['decision']):
    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),decision,ha='center',va='bottom',fontsize=8,rotation=0)
ax.set_ylabel('Chi-square statistic'); ax.set_title('Chi-Square Test of Independence Results')
ax.grid(axis='y',alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG,'17_chi_square_results.png'),dpi=180); plt.close(fig)
print('Statistical tables, report and charts generated.')
