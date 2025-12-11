import numpy as np
from src.agent import TutorialAgent, StudentResponse
from src.q_learning import QLearningSequencer
from src.reinforce import REINFORCEDifficultyAdjuster
from src.custom_tool import PerformanceAnalyzer


class IntegratedTutorialSystem:
    def __init__(self, topics, concepts):
        self.agent = TutorialAgent(topics, concepts)
        self.q_sequencer = QLearningSequencer(self.agent)
        self.difficulty_adjuster = REINFORCEDifficultyAdjuster(self.agent)
        self.performance_analyzer = PerformanceAnalyzer(self.agent)
        self.training_episodes = 0
        self.evaluation_episodes = 0
        
    def train_episode(self, max_steps=20, student_profile=None):
        self.agent.reset_session()
        
        if student_profile is not None:
            ability = student_profile.get('ability', 0.5)
            for i in range(3):
                q = np.random.choice(self.agent.questions)
                prob = ability * (1.0 - q.difficulty * 0.5)
                is_correct = np.random.random() < prob
                response = StudentResponse(
                    question_id=q.id, answer="sim", is_correct=is_correct,
                    time_taken=np.random.uniform(5, 30), 
                    attempts=1 if is_correct else np.random.randint(2, 4)
                )
                self.agent.record_response(response)
        
        episode_reward = 0.0
        steps = 0
        
        for step in range(max_steps):
            state = self.agent.get_student_state()
            
            if step % 5 == 0 and len(self.agent.session_history) > 3:
                analysis = self.performance_analyzer.analyze_student_performance(state)
                if analysis['weakest_topic'] in state['topic_progress']:
                    weak_progress = state['topic_progress'][analysis['weakest_topic']]
                    if weak_progress < 0.3:
                        state = state.copy()
                        state['avg_difficulty'] = max(0.2, state['avg_difficulty'] - 0.1)
            
            diff_adj = self.difficulty_adjuster.select_action(state)
            target_diff = state['avg_difficulty'] + diff_adj
            target_diff = np.clip(target_diff, 0.0, 1.0)
            
            adj_state = state.copy()
            adj_state['avg_difficulty'] = target_diff
            
            q_id = self.q_sequencer.select_action(adj_state)
            question = None
            for q in self.agent.questions:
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
                question_id=q_id, answer="sim", is_correct=is_correct,
                time_taken=np.random.uniform(5, 30), 
                attempts=1 if is_correct else np.random.randint(2, 4)
            )
            
            prev_state = state.copy()
            self.agent.record_response(response)
            next_state = self.agent.get_student_state()
            
            q_reward = self.q_sequencer._calculate_reward(question, response, prev_state)
            r_reward = self.difficulty_adjuster._calculate_reward(diff_adj, question, response, prev_state)
            
            done = (step == max_steps - 1)
            self.q_sequencer.update(prev_state, q_id, q_reward, next_state, done)
            self.difficulty_adjuster.record_step(prev_state, diff_adj, r_reward)
            
            episode_reward += q_reward + r_reward
            steps += 1
            
            all_done = True
            for progress in next_state['topic_progress'].values():
                if progress < 0.8:
                    all_done = False
                    break
            if all_done:
                break
        
        self.difficulty_adjuster.update_policy()
        self.q_sequencer.decay_exploration()
        
        self.q_sequencer.episode_rewards.append(episode_reward)
        self.q_sequencer.episode_lengths.append(steps)
        
        self.training_episodes += 1
        
        final_prog = np.mean(list(next_state['topic_progress'].values()))
        
        return {
            'episode': self.training_episodes,
            'total_reward': episode_reward,
            'steps': steps,
            'final_correct_rate': next_state['correct_rate'],
            'final_progress': final_prog
        }
    
    def evaluate(self, num_episodes=10, max_steps=20):
        old_eps = self.q_sequencer.eps
        self.q_sequencer.eps = 0.0
        
        results = []
        for i in range(num_episodes):
            ability = np.random.uniform(0.3, 0.9)
            stats = self.train_episode(max_steps, {'ability': ability})
            results.append(stats)
        
        self.q_sequencer.eps = old_eps
        self.evaluation_episodes += num_episodes
        
        rewards = [r['total_reward'] for r in results]
        correct_rates = [r['final_correct_rate'] for r in results]
        progresses = [r['final_progress'] for r in results]
        step_counts = [r['steps'] for r in results]
        
        return {
            'avg_reward': np.mean(rewards),
            'avg_correct_rate': np.mean(correct_rates),
            'avg_progress': np.mean(progresses),
            'avg_steps': np.mean(step_counts),
            'std_reward': np.std(rewards)
        }
    
    def get_system_statistics(self):
        return {
            'training_episodes': self.training_episodes,
            'evaluation_episodes': self.evaluation_episodes,
            'q_learning': self.q_sequencer.get_statistics(),
            'reinforce': self.difficulty_adjuster.get_statistics(),
            'performance_analyzer': self.performance_analyzer.get_insights_summary()
        }
