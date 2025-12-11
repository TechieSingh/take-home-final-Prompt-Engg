import numpy as np
from collections import defaultdict
from src.agent import TutorialAgent


class QLearningSequencer:
    def __init__(self, agent, lr=0.1, gamma=0.9, eps=0.2, eps_decay=0.995):
        self.agent = agent
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.eps_start = eps
        self.eps_decay = eps_decay
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.episode_rewards = []
        self.episode_lengths = []
        
    def _discretize(self, state):
        cr = state['correct_rate']
        cr_bin = int(np.clip(cr * 5, 0, 4))
        
        diff = state['avg_difficulty']
        diff_bin = int(np.clip(diff * 5, 0, 4))
        
        q_count = state['total_questions']
        q_bin = min(int(q_count / 5), 4)
        
        return (cr_bin, diff_bin, q_bin)
    
    def _get_actions(self, state):
        target = state['avg_difficulty']
        diff_range = (max(0.0, target - 0.2), min(1.0, target + 0.2))
        qs = self.agent.get_questions_by_difficulty(diff_range)
        if len(qs) == 0:
            qs = self.agent.questions
        return [q.id for q in qs]
    
    def _calculate_reward(self, question, response, prev_state):
        reward = 0.0
        
        if response.is_correct:
            reward += 10.0
            reward += question.difficulty * 5.0
        else:
            reward -= 5.0
            reward += question.difficulty * 2.0
        
        diff_match = 1.0 - abs(question.difficulty - prev_state['avg_difficulty'])
        reward += diff_match * 3.0
        
        curr_state = self.agent.get_student_state()
        prev_prog = prev_state['topic_progress'].get(question.topic, 0.0)
        curr_prog = curr_state['topic_progress'].get(question.topic, 0.0)
        prog_gain = curr_prog - prev_prog
        reward += prog_gain * 20.0
        
        if response.attempts > 3:
            reward -= 2.0
        
        return reward
    
    def select_action(self, state):
        actions = self._get_actions(state)
        if len(actions) == 0:
            all_ids = [q.id for q in self.agent.questions]
            return np.random.choice(all_ids)
        
        s = self._discretize(state)
        
        if np.random.random() < self.eps:
            return np.random.choice(actions)
        
        q_vals = {}
        for a in actions:
            q_vals[a] = self.q_table[s][a]
        
        if len(q_vals) == 0 or all(v == 0.0 for v in q_vals.values()):
            return np.random.choice(actions)
        
        best_action = max(q_vals, key=q_vals.get)
        return best_action
    
    def update(self, state, action, reward, next_state, done=False):
        s = self._discretize(state)
        s_next = self._discretize(next_state)
        
        current_q = self.q_table[s][action]
        
        if done:
            target = reward
        else:
            next_actions = self._get_actions(next_state)
            if len(next_actions) > 0:
                max_next = max([self.q_table[s_next][a] for a in next_actions], default=0.0)
            else:
                max_next = 0.0
            target = reward + self.gamma * max_next
        
        self.q_table[s][action] = current_q + self.lr * (target - current_q)
    
    def decay_exploration(self):
        self.eps = self.eps * self.eps_decay
        self.eps = max(0.01, self.eps)
    
    def get_statistics(self):
        avg_r = 0.0
        if len(self.episode_rewards) > 0:
            avg_r = np.mean(self.episode_rewards)
        
        avg_len = 0.0
        if len(self.episode_lengths) > 0:
            avg_len = np.mean(self.episode_lengths)
        
        return {
            'q_table_size': len(self.q_table),
            'exploration_rate': self.eps,
            'total_episodes': len(self.episode_rewards),
            'avg_reward': avg_r,
            'avg_episode_length': avg_len
        }
