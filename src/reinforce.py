import numpy as np
from src.agent import TutorialAgent


class REINFORCEDifficultyAdjuster:
    def __init__(self, agent, lr=0.01, gamma=0.99):
        self.agent = agent
        self.lr = lr
        self.gamma = gamma
        self.action_space = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
        self.n_actions = len(self.action_space)
        self.feature_size = 4
        self.theta = np.random.randn(self.feature_size, self.n_actions) * 0.1
        self.episode_states = []
        self.episode_actions = []
        self.episode_rewards = []
        self.episode_rewards_history = []
        self.policy_entropy_history = []
        
    def _features(self, state):
        f = np.zeros(self.feature_size)
        f[0] = state['correct_rate']
        f[1] = state['avg_difficulty']
        topic_prog = state['topic_progress']
        prog_values = list(topic_prog.values())
        f[2] = np.mean(prog_values)
        if len(prog_values) > 1:
            f[3] = np.std(prog_values)
        else:
            f[3] = 0.0
        return f
    
    def _softmax(self, features):
        prefs = features @ self.theta
        exp_prefs = np.exp(prefs - np.max(prefs))
        return exp_prefs / np.sum(exp_prefs)
    
    def select_action(self, state):
        f = self._features(state)
        probs = self._softmax(f)
        idx = np.random.choice(self.n_actions, p=probs)
        return self.action_space[idx]
    
    def _calculate_reward(self, adjustment, question, response, prev_state):
        reward = 0.0
        
        expected_diff = prev_state['avg_difficulty'] + adjustment
        diff_error = abs(question.difficulty - expected_diff)
        reward -= diff_error * 10.0
        
        if response.is_correct:
            reward += 15.0
            if 0.3 <= question.difficulty <= 0.7:
                reward += 5.0
        else:
            reward -= 5.0
            if question.difficulty > prev_state['avg_difficulty']:
                reward += 2.0
        
        if 0.2 <= question.difficulty <= 0.8:
            reward += 3.0
        
        curr_state = self.agent.get_student_state()
        prev_prog = prev_state['topic_progress'].get(question.topic, 0.0)
        curr_prog = curr_state['topic_progress'].get(question.topic, 0.0)
        prog_gain = curr_prog - prev_prog
        reward += prog_gain * 25.0
        
        return reward
    
    def record_step(self, state, action, reward):
        self.episode_states.append(state)
        self.episode_actions.append(action)
        self.episode_rewards.append(reward)
    
    def _returns(self):
        returns = np.zeros(len(self.episode_rewards))
        G = 0
        for t in reversed(range(len(self.episode_rewards))):
            G = self.gamma * G + self.episode_rewards[t]
            returns[t] = G
        return returns
    
    def update_policy(self):
        if len(self.episode_states) == 0:
            return
        
        returns = self._returns()
        returns = returns - np.mean(returns)
        returns = returns / (np.std(returns) + 1e-8)
        
        grad = np.zeros_like(self.theta)
        
        for t in range(len(self.episode_states)):
            state = self.episode_states[t]
            action = self.episode_actions[t]
            ret = returns[t]
            
            f = self._features(state)
            probs = self._softmax(f)
            
            idx = np.where(self.action_space == action)[0][0]
            one_hot = np.zeros(self.n_actions)
            one_hot[idx] = 1.0
            
            policy_grad = np.outer(f, one_hot - probs)
            grad += policy_grad * ret
        
        self.theta += self.lr * grad / len(self.episode_states)
        
        self.episode_rewards_history.append(np.sum(self.episode_rewards))
        
        avg_f = np.mean([self._features(s) for s in self.episode_states], axis=0)
        avg_probs = self._softmax(avg_f)
        entropy = -np.sum(avg_probs * np.log(avg_probs + 1e-8))
        self.policy_entropy_history.append(entropy)
        
        self.episode_states = []
        self.episode_actions = []
        self.episode_rewards = []
    
    def get_statistics(self):
        avg_r = 0.0
        if len(self.episode_rewards_history) > 0:
            recent = self.episode_rewards_history[-100:]
            avg_r = np.mean(recent)
        
        entropy = 0.0
        if len(self.policy_entropy_history) > 0:
            entropy = self.policy_entropy_history[-1]
        
        return {
            'total_episodes': len(self.episode_rewards_history),
            'avg_reward': avg_r,
            'policy_entropy': entropy,
            'theta_norm': np.linalg.norm(self.theta)
        }
