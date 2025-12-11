import numpy as np
from scipy import stats


def confidence_interval(data, confidence=0.95):
    n = len(data)
    mean = np.mean(data)
    std_err = stats.sem(data)
    t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
    h = std_err * t_val
    return mean - h, mean + h


def t_test(group1, group2):
    t_stat, p_value = stats.ttest_ind(group1, group2)
    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'mean_diff': np.mean(group1) - np.mean(group2)
    }


def compare_methods(rl_results, baseline_results, metric='total_reward'):
    rl_values = [r[metric] for r in rl_results]
    baseline_values = [r[metric] for r in baseline_results]
    
    rl_ci = confidence_interval(rl_values)
    baseline_ci = confidence_interval(baseline_values)
    
    test_result = t_test(rl_values, baseline_values)
    
    rl_mean = np.mean(rl_values)
    baseline_mean = np.mean(baseline_values)
    improvement = ((rl_mean - baseline_mean) / baseline_mean) * 100
    
    return {
        'rl_mean': rl_mean,
        'rl_ci': rl_ci,
        'baseline_mean': baseline_mean,
        'baseline_ci': baseline_ci,
        'improvement': improvement,
        't_test': test_result
    }

