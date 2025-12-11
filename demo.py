import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from src.integrated_system import IntegratedTutorialSystem
from src.agent import StudentResponse


def print_sep():
    print("\n" + "="*70)


def demo_episode(system, ep_num, ability, show_details=True):
    print_sep()
    print(f"Episode {ep_num} - Student Ability: {ability:.2f}")
    print_sep()
    
    system.agent.reset_session()
    student_profile = {'ability': ability}
    
    state = system.agent.get_student_state()
    print(f"\nInitial State:")
    print(f"  Correct Rate: {state['correct_rate']:.2f}")
    print(f"  Avg Difficulty: {state['avg_difficulty']:.2f}")
    prog_vals = list(state['topic_progress'].values())
    print(f"  Progress: {np.mean(prog_vals):.2f}")
    
    correct_count = 0
    total = 0
    
    for step in range(10):
        state = system.agent.get_student_state()
        
        diff_adj = system.difficulty_adjuster.select_action(state)
        target_diff = state['avg_difficulty'] + diff_adj
        target_diff = np.clip(target_diff, 0.0, 1.0)
        
        adj_state = state.copy()
        adj_state['avg_difficulty'] = target_diff
        
        q_id = system.q_sequencer.select_action(adj_state)
        question = None
        for q in system.agent.questions:
            if q.id == q_id:
                question = q
                break
        
        prob_correct = ability * (1.0 - question.difficulty * 0.3)
        is_correct = np.random.random() < prob_correct
        
        response = StudentResponse(
            question_id=q_id, 
            answer="demo", 
            is_correct=is_correct,
            time_taken=np.random.uniform(5, 30),
            attempts=1 if is_correct else np.random.randint(2, 4)
        )
        
        system.agent.record_response(response)
        state = system.agent.get_student_state()
        
        if is_correct:
            correct_count += 1
        total += 1
        
        if show_details and step < 5:
            print(f"\n  Q{step + 1}:")
            print(f"    Topic: {question.topic}, Concept: {question.concept}")
            print(f"    Difficulty: {question.difficulty:.2f} (adj: {diff_adj:+.2f})")
            result_str = 'CORRECT' if is_correct else 'WRONG'
            print(f"    Result: {result_str}")
    
    print(f"\n  ... ({total} questions total)")
    print(f"\nFinal:")
    print(f"  Questions: {total}")
    pct = (correct_count/total*100) if total > 0 else 0
    print(f"  Correct: {correct_count} ({pct:.1f}%)")
    print(f"  Final Rate: {state['correct_rate']:.2f}")
    prog_vals = list(state['topic_progress'].values())
    print(f"  Final Progress: {np.mean(prog_vals):.2f}")
    
    prog_vals = list(state['topic_progress'].values())
    return {
        'correct_rate': correct_count / total if total > 0 else 0,
        'progress': np.mean(prog_vals),
        'questions': total
    }


def main():
    print("="*70)
    print("Tutorial Agent Demo")
    print("="*70)
    
    topics = ['Math', 'Science', 'History']
    concepts = {
        'Math': ['Algebra', 'Geometry', 'Calc'],
        'Science': ['Physics', 'Chem', 'Bio'],
        'History': ['Ancient', 'Medieval', 'Modern']
    }
    
    system = IntegratedTutorialSystem(topics, concepts)
    
    print("\n\nBEFORE TRAINING")
    print("="*70)
    
    before_results = []
    for i in range(3):
        ability = np.random.uniform(0.4, 0.7)
        result = demo_episode(system, i+1, ability, show_details=(i==0))
        before_results.append(result)
    
    avg_before = {
        'correct_rate': np.mean([r['correct_rate'] for r in before_results]),
        'progress': np.mean([r['progress'] for r in before_results])
    }
    
    print_sep()
    print("BEFORE SUMMARY:")
    print(f"  Avg Correct: {avg_before['correct_rate']:.2f}")
    print(f"  Avg Progress: {avg_before['progress']:.2f}")
    
    print("\n\nTRAINING...")
    print("="*70)
    print("Training on 50 episodes...")
    
    for ep in range(50):
        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep + 1}/50...")
        ability = np.random.uniform(0.3, 0.9)
        system.train_episode(max_steps=15, student_profile={'ability': ability})
    
    print("Training done!")
    
    print("\n\nAFTER TRAINING")
    print("="*70)
    
    old_eps = system.q_sequencer.eps
    system.q_sequencer.eps = 0.0
    
    after_results = []
    for i in range(3):
        ability = np.random.uniform(0.4, 0.7)
        result = demo_episode(system, i+1, ability, show_details=(i==0))
        after_results.append(result)
    
    system.q_sequencer.eps = old_eps
    
    avg_after = {
        'correct_rate': np.mean([r['correct_rate'] for r in after_results]),
        'progress': np.mean([r['progress'] for r in after_results])
    }
    
    print_sep()
    print("AFTER SUMMARY:")
    print(f"  Avg Correct: {avg_after['correct_rate']:.2f}")
    print(f"  Avg Progress: {avg_after['progress']:.2f}")
    
    print("\n\nCOMPARISON")
    print("="*70)
    
    cr_imp = ((avg_after['correct_rate'] - avg_before['correct_rate']) / avg_before['correct_rate'] * 100)
    prog_imp = ((avg_after['progress'] - avg_before['progress']) / (avg_before['progress'] + 0.01) * 100)
    
    print(f"\nCorrect Rate:")
    print(f"  Before: {avg_before['correct_rate']:.2f}")
    print(f"  After:  {avg_after['correct_rate']:.2f}")
    print(f"  Change: {cr_imp:+.1f}%")
    
    print(f"\nProgress:")
    print(f"  Before: {avg_before['progress']:.2f}")
    print(f"  After:  {avg_after['progress']:.2f}")
    print(f"  Change: {prog_imp:+.1f}%")
    
    stats = system.get_system_statistics()
    print("\n\nSTATS")
    print("="*70)
    print(f"Q-Learning:")
    print(f"  States: {stats['q_learning']['q_table_size']}")
    print(f"  Epsilon: {stats['q_learning']['exploration_rate']:.3f}")
    print(f"  Avg Reward: {stats['q_learning']['avg_reward']:.2f}")
    
    print(f"\nREINFORCE:")
    print(f"  Avg Reward: {stats['reinforce']['avg_reward']:.2f}")
    print(f"  Entropy: {stats['reinforce']['policy_entropy']:.3f}")
    
    print(f"\nPerformance Analyzer (Custom Tool):")
    analyzer_summary = stats.get('performance_analyzer', {})
    if isinstance(analyzer_summary, dict):
        print(f"  Total Analyses: {analyzer_summary.get('total_analyses', 0)}")
        if analyzer_summary.get('most_common_strength'):
            print(f"  Common Strength: {analyzer_summary['most_common_strength']}")
        if analyzer_summary.get('most_common_weakness'):
            print(f"  Common Weakness: {analyzer_summary['most_common_weakness']}")
    
    print("\n\nAll done! :)")


if __name__ == '__main__':
    main()
