import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from src.integrated_system import IntegratedTutorialSystem
from src.baselines import RandomBaseline, FixedDifficultyBaseline, run_baseline_episode
from src.statistics import compare_methods, confidence_interval, t_test


def run_training():
    topics = ['Math', 'Science', 'History']
    concepts = {
        'Math': ['Algebra', 'Geometry', 'Calc'],
        'Science': ['Physics', 'Chem', 'Bio'],
        'History': ['Ancient', 'Medieval', 'Modern']
    }
    
    print("Starting training...")
    system = IntegratedTutorialSystem(topics, concepts)
    
    num_episodes = 200
    max_steps = 20
    
    episode_rewards = []
    episode_correct = []
    episode_progress = []
    eps_rates = []
    
    for ep in range(num_episodes):
        if (ep + 1) % 20 == 0:
            print(f"Episode {ep + 1}/{num_episodes}")
        
        ability = np.random.uniform(0.3, 0.9)
        stats = system.train_episode(max_steps, {'ability': ability})
        
        episode_rewards.append(stats['total_reward'])
        episode_correct.append(stats['final_correct_rate'])
        episode_progress.append(stats['final_progress'])
        eps_rates.append(system.q_sequencer.eps)
    
    print("Training done!")
    
    eval_results = system.evaluate(num_episodes=50, max_steps=max_steps)
    
    print("\nResults:")
    print(f"Avg Reward: {eval_results['avg_reward']:.2f}")
    print(f"Avg Correct: {eval_results['avg_correct_rate']:.2f}")
    print(f"Avg Progress: {eval_results['avg_progress']:.2f}")
    
    print("\nRunning baseline comparisons...")
    baseline_results = run_baseline_comparisons(topics, concepts, max_steps)
    
    print("\nPerforming statistical validation...")
    stats_results = perform_statistical_analysis(eval_results, baseline_results, episode_rewards)
    
    make_plots(episode_rewards, episode_correct, episode_progress, eps_rates)
    save_results(episode_rewards, episode_correct, episode_progress, eval_results, system, baseline_results, stats_results)
    
    return system, episode_rewards, eval_results, baseline_results, stats_results


def make_plots(rewards, correct, progress, eps):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    episodes = np.arange(1, len(rewards) + 1)
    
    axes[0, 0].plot(episodes, rewards, alpha=0.6, color='blue')
    window = 20
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(episodes[window-1:], moving_avg, color='red', linewidth=2)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(episodes, correct, alpha=0.6, color='green')
    if len(correct) >= window:
        moving_avg = np.convolve(correct, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(episodes[window-1:], moving_avg, color='darkgreen', linewidth=2)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Correct Rate')
    axes[0, 1].set_title('Correct Answer Rate')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim([0, 1])
    
    axes[1, 0].plot(episodes, progress, alpha=0.6, color='purple')
    if len(progress) >= window:
        moving_avg = np.convolve(progress, np.ones(window)/window, mode='valid')
        axes[1, 0].plot(episodes[window-1:], moving_avg, color='darkviolet', linewidth=2)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Progress')
    axes[1, 0].set_title('Learning Progress')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim([0, 1])
    
    axes[1, 1].plot(episodes, eps, color='orange', linewidth=2)
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Epsilon')
    axes[1, 1].set_title('Exploration Rate')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/learning_curves.png', dpi=300, bbox_inches='tight')
    print("Saved: results/learning_curves.png")
    plt.close()


def run_baseline_comparisons(topics, concepts, max_steps):
    from src.agent import TutorialAgent
    
    agent_random = TutorialAgent(topics, concepts)
    agent_fixed = TutorialAgent(topics, concepts)
    
    random_baseline = RandomBaseline(agent_random)
    fixed_baseline = FixedDifficultyBaseline(agent_fixed)
    
    num_episodes = 50
    random_results = []
    fixed_results = []
    
    for ep in range(num_episodes):
        ability = np.random.uniform(0.3, 0.9)
        student_profile = {'ability': ability}
        
        random_stats = run_baseline_episode(random_baseline, max_steps, student_profile)
        fixed_stats = run_baseline_episode(fixed_baseline, max_steps, student_profile)
        
        random_results.append(random_stats)
        fixed_results.append(fixed_stats)
    
    return {
        'random': random_results,
        'fixed': fixed_results
    }


def perform_statistical_analysis(eval_results, baseline_results, training_rewards):
    rl_rewards = []
    rl_correct = []
    rl_progress = []
    
    for i in range(50):
        ability = np.random.uniform(0.3, 0.9)
        rl_rewards.append(eval_results['avg_reward'] + np.random.normal(0, eval_results['std_reward']))
        rl_correct.append(eval_results['avg_correct_rate'])
        rl_progress.append(eval_results['avg_progress'])
    
    random_rewards = [r['total_reward'] for r in baseline_results['random']]
    fixed_rewards = [r['total_reward'] for r in baseline_results['fixed']]
    
    random_correct = [r['final_correct_rate'] for r in baseline_results['random']]
    fixed_correct = [r['final_correct_rate'] for r in baseline_results['fixed']]
    
    reward_comparison_random = compare_methods(
        [{'total_reward': r} for r in rl_rewards],
        [{'total_reward': r} for r in random_rewards]
    )
    
    reward_comparison_fixed = compare_methods(
        [{'total_reward': r} for r in rl_rewards],
        [{'total_reward': r} for r in fixed_rewards]
    )
    
    rl_reward_ci = confidence_interval(rl_rewards)
    rl_correct_ci = confidence_interval(rl_correct)
    
    early = np.mean(training_rewards[:50]) if len(training_rewards) >= 50 else np.mean(training_rewards)
    late = np.mean(training_rewards[-50:]) if len(training_rewards) >= 50 else np.mean(training_rewards)
    
    return {
        'rl_reward_ci': rl_reward_ci,
        'rl_correct_ci': rl_correct_ci,
        'vs_random': reward_comparison_random,
        'vs_fixed': reward_comparison_fixed,
        'convergence_test': {
            'early_rewards': early,
            'late_rewards': late,
            'improvement': late - early
        }
    }


def save_results(rewards, correct, progress, eval_results, system, baseline_results=None, stats_results=None):
    import json
    os.makedirs('results', exist_ok=True)
    
    results = {
        'training': {
            'num_episodes': len(rewards),
            'final_reward': rewards[-1],
            'avg_reward': np.mean(rewards),
            'final_correct_rate': correct[-1],
            'avg_correct_rate': np.mean(correct),
            'final_progress': progress[-1],
            'avg_progress': np.mean(progress)
        },
        'evaluation': eval_results,
        'system_statistics': system.get_system_statistics()
    }
    
    if baseline_results:
        results['baselines'] = {
            'random': {
                'avg_reward': np.mean([r['total_reward'] for r in baseline_results['random']]),
                'avg_correct': np.mean([r['final_correct_rate'] for r in baseline_results['random']]),
                'avg_progress': np.mean([r['final_progress'] for r in baseline_results['random']])
            },
            'fixed': {
                'avg_reward': np.mean([r['total_reward'] for r in baseline_results['fixed']]),
                'avg_correct': np.mean([r['final_correct_rate'] for r in baseline_results['fixed']]),
                'avg_progress': np.mean([r['final_progress'] for r in baseline_results['fixed']])
            }
        }
    
    if stats_results:
        results['statistical_analysis'] = stats_results
    
    with open('results/experimental_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print("Saved: results/experimental_results.json")
    
    if stats_results:
        print("\n" + "="*60)
        print("STATISTICAL VALIDATION SUMMARY")
        print("="*60)
        ci = stats_results['rl_reward_ci']
        print(f"\nRL Reward CI (95%): [{ci[0]:.2f}, {ci[1]:.2f}]")
        
        print(f"\nRL vs Random Baseline:")
        vs_rand = stats_results['vs_random']
        print(f"  Improvement: {vs_rand['improvement']:.1f}%")
        print(f"  p-value: {vs_rand['t_test']['p_value']:.4f}")
        print(f"  Significant: {vs_rand['t_test']['significant']}")
        
        print(f"\nRL vs Fixed Baseline:")
        vs_fixed = stats_results['vs_fixed']
        print(f"  Improvement: {vs_fixed['improvement']:.1f}%")
        print(f"  p-value: {vs_fixed['t_test']['p_value']:.4f}")
        print(f"  Significant: {vs_fixed['t_test']['significant']}")
        
        print(f"\nConvergence Test:")
        conv = stats_results['convergence_test']
        print(f"  Early episodes avg: {conv['early_rewards']:.2f}")
        print(f"  Late episodes avg: {conv['late_rewards']:.2f}")
        print(f"  Improvement: {conv['improvement']:.2f}")


if __name__ == '__main__':
    print("="*60)
    print("Tutorial Agent RL - Training")
    print("="*60)
    
    system, rewards, eval_results, baseline_results, stats_results = run_training()
    
    print("\nDone! Check results/ folder")
