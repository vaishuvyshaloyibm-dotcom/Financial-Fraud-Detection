"""Statistical analysis for the synthetic financial-fraud project.
Only two inferential tests are used: Welch's independent-samples t-test
and the Pearson chi-square test of independence.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

CLEANED_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'cleaned_data.csv')
REPORT_PATH = os.path.join(os.path.dirname(__file__), '..', 'reports', 'statistical_analysis_report.txt')
ALPHA = 0.05
NUMERICAL_FEATURES = ['transaction_amount','transactions_last_24h','distance_from_home_km','international_transaction','failed_attempts','account_age_days','transaction_hour']
CATEGORICAL_FEATURES = ['merchant_category','payment_method','country','device_type']


def descriptive_statistics(df):
    cols = [c for c in NUMERICAL_FEATURES if c in df.columns]
    out = df[cols].describe().T
    out['median'] = df[cols].median()
    out['mode'] = [df[c].mode().iloc[0] if not df[c].mode().empty else np.nan for c in cols]
    out['variance'] = df[cols].var()
    out['skewness'] = df[cols].skew()
    out['kurtosis'] = df[cols].kurtosis()
    return out


def welch_t_tests(df):
    """H0: genuine and fraud means are equal; H1: means differ."""
    rows=[]
    for col in [c for c in NUMERICAL_FEATURES if c in df.columns]:
        g=df.loc[df.is_fraud==0,col].dropna().astype(float)
        f=df.loc[df.is_fraud==1,col].dropna().astype(float)
        if len(g)<2 or len(f)<2: continue
        t,p=stats.ttest_ind(g,f,equal_var=False,nan_policy='omit')
        rows.append({'feature':col,'genuine_n':len(g),'fraud_n':len(f),
                     'genuine_mean':g.mean(),'fraud_mean':f.mean(),
                     'mean_difference_fraud_minus_genuine':f.mean()-g.mean(),
                     't_statistic':float(t),'p_value':float(p),
                     'alpha':ALPHA,'decision':'Reject H0' if p<ALPHA else 'Fail to reject H0'})
    return pd.DataFrame(rows)


def chi_square_tests(df):
    """H0: categorical feature and fraud label are independent; H1: associated."""
    rows=[]
    for col in [c for c in CATEGORICAL_FEATURES if c in df.columns]:
        tab=pd.crosstab(df[col],df['is_fraud'])
        chi,p,dof,expected=stats.chi2_contingency(tab, correction=False)
        n=tab.to_numpy().sum(); k=min(tab.shape)-1
        v=float(np.sqrt(chi/(n*k))) if n and k>0 else np.nan
        rows.append({'feature':col,'chi_square_statistic':float(chi),'degrees_of_freedom':int(dof),
                     'p_value':float(p),'cramers_v':v,'expected_cells_below_5':int((expected<5).sum()),
                     'alpha':ALPHA,'decision':'Reject H0' if p<ALPHA else 'Fail to reject H0'})
    return pd.DataFrame(rows)


def build_report(df):
    desc=descriptive_statistics(df); welch=welch_t_tests(df); chi=chi_square_tests(df)
    parts=['STATISTICAL ANALYSIS — FINANCIAL FRAUD DETECTION',
           f'Records: {len(df):,} | Genuine: {(df.is_fraud==0).sum():,} | Fraud: {(df.is_fraud==1).sum():,}',
           'Dataset is synthetic; results describe this dataset only.',
           '\nDESCRIPTIVE STATISTICS (count, mean, std, min, quartiles, max, median, mode, variance, skewness, kurtosis)',
           desc.to_string(),
           '\nWELCH INDEPENDENT-SAMPLES T-TEST',
           'H0: Genuine and fraud transaction-feature means are equal. H1: Means differ. Alpha=0.05.',
           welch.to_string(index=False),
           '\nPEARSON CHI-SQUARE TEST OF INDEPENDENCE',
           'H0: Categorical feature and fraud label are independent. H1: They are associated. Alpha=0.05.',
           chi.to_string(index=False),
           '\nInterpretation: p < 0.05 means reject H0; otherwise fail to reject H0. Statistical association does not prove causation. For chi-square, inspect expected_cells_below_5; a non-zero count warns that the usual expected-frequency guideline is not fully met.']
    return '\n'.join(parts)


def save_report(report_text, report_path=REPORT_PATH):
    os.makedirs(os.path.dirname(report_path),exist_ok=True)
    with open(report_path,'w',encoding='utf-8') as f: f.write(report_text)


def run_statistical_analysis(cleaned_path=CLEANED_DATA_PATH, report_path=REPORT_PATH):
    df=pd.read_csv(cleaned_path)
    results={'descriptive':descriptive_statistics(df),'welch':welch_t_tests(df),'chi_square':chi_square_tests(df)}
    save_report(build_report(df),report_path)
    return results

if __name__=='__main__':
    r=run_statistical_analysis()
    print('Welch t-test results:\n',r['welch'].to_string(index=False))
    print('\nChi-square results:\n',r['chi_square'].to_string(index=False))
