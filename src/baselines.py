import numpy as np
from src.agent import TutorialAgent, StudentResponse


class RandomBaseline:
    def __init__(self, agent):
        self.agent = agent
    
    def select_question(self, state):
        all_ids = [q.id for q in self.agent.questions]
        return np.random.choice(all_ids)
    
    def select_difficulty_adjustment(self, state):
        return np.random.choice([-0.2, -0.1, 0.0, 0.1, 0.2])


class FixedDifficultyBaseline:
    def __init__(self, agent):
        self.agent = agent
        self.target_difficulty = 0.5
    
    def select_question(self, state):
        questions = self.agent.get_questions_by_difficulty(
            (self.target_difficulty - 0.1, self.target_difficulty + 0.1)
        )
        if len(questions) == 0:
            questions = self.agent.questions
        ids = [q.id for q in questions]
        return np.random.choice(ids)
    
    def select_difficulty_adjustment(self, state):
        return 0.0


def run_baseline_episode(baseline, max_steps=20, student_profile=None):
    baseline.agent.reset_session()
    
    if student_profile is not None:
        ability = student_profile.get('ability', 0.5)
        for i in range(3):
            q = np.random.choice(baseline.agent.questions)
            prob = ability * (1.0 - q.difficulty * 0.5)
            is_correct = np.random.random() < prob
            response = StudentResponse(
                question_id=q.id, answer="baseline", is_correct=is_correct,
                time_taken=np.random.uniform(5, 30), 
                attempts=1 if is_correct else np.random.randint(2, 4)
            )
            baseline.agent.record_response(response)
    
    total_reward = 0.0
    steps = 0
    
    for step in range(max_steps):
        state = baseline.agent.get_student_state()
        
        diff_adj = baseline.select_difficulty_adjustment(state)
        q_id = baseline.select_question(state)
        
        question = None
        for q in baseline.agent.questions:
            if q.id == q_id:
                question = q
                break
        
        if student_profile is not None:
            ability = student_profile.get('ability', 0.5)
            prob_correct = ability * (1.0 - question.difficulty * 0.3)
            is_correct = np.random.random() < prob_correct
        else:
            is_correct = np.random.random() > question.difficulty
        
        response = StudentResponse(
            question_id=q_id, answer="baseline", is_correct=is_correct,
            time_taken=np.random.uniform(5, 30), 
            attempts=1 if is_correct else np.random.randint(2, 4)
        )
        
        prev_state = state.copy()
        baseline.agent.record_response(response)
        next_state = baseline.agent.get_student_state()
        
        if is_correct:
            reward = 10.0 + question.difficulty * 5.0
        else:
            reward = -5.0 + question.difficulty * 2.0
        total_reward += reward
        steps += 1
        
        all_done = True
        for progress in next_state['topic_progress'].values():
            if progress < 0.8:
                all_done = False
                break
        if all_done:
            break
    
    final_prog = np.mean(list(next_state['topic_progress'].values()))
    
    return {
        'total_reward': total_reward,
        'steps': steps,
        'final_correct_rate': next_state['correct_rate'],
        'final_progress': final_prog
    }

