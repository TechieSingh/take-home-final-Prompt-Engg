import numpy as np
from src.agent import TutorialAgent


class PerformanceAnalyzer:
    """Custom tool that analyzes student performance patterns and provides insights."""
    
    def __init__(self, agent: TutorialAgent):
        self.agent = agent
        self.analysis_history = []
        
    def analyze_student_performance(self, state):
        """Analyzes current student state and provides performance insights."""
        topic_performance = {}
        
        for topic in self.agent.topics:
            topic_responses = [
                r for r in self.agent.session_history
                if self._get_question_topic(r.question_id) == topic
            ]
            
            if len(topic_responses) > 0:
                correct_rate = sum(1 for r in topic_responses if r.is_correct) / len(topic_responses)
                topic_performance[topic] = {
                    'correct_rate': correct_rate,
                    'question_count': len(topic_responses),
                    'progress': state['topic_progress'].get(topic, 0.0)
                }
            else:
                topic_performance[topic] = {
                    'correct_rate': 0.5,
                    'question_count': 0,
                    'progress': state['topic_progress'].get(topic, 0.0)
                }
        
        strongest = max(topic_performance.items(), 
                       key=lambda x: x[1]['correct_rate'] * x[1]['progress'])
        weakest = min(topic_performance.items(),
                     key=lambda x: x[1]['correct_rate'] * x[1]['progress'])
        
        overall_correct = state['correct_rate']
        if overall_correct > 0.7:
            recommended_diff = (0.6, 0.9)
        elif overall_correct > 0.5:
            recommended_diff = (0.4, 0.7)
        else:
            recommended_diff = (0.2, 0.5)
        
        recent_trend = self._analyze_trend()
        
        analysis = {
            'strongest_topic': strongest[0],
            'weakest_topic': weakest[0],
            'recommended_difficulty_range': recommended_diff,
            'learning_trend': recent_trend,
            'topic_performance': {k: v['correct_rate'] for k, v in topic_performance.items()}
        }
        
        self.analysis_history.append(analysis)
        return analysis
    
    def _get_question_topic(self, question_id):
        for q in self.agent.questions:
            if q.id == question_id:
                return q.topic
        return None
    
    def _analyze_trend(self):
        if len(self.agent.session_history) < 10:
            return "insufficient_data"
        
        mid = len(self.agent.session_history) // 2
        first_half = self.agent.session_history[:mid]
        second_half = self.agent.session_history[mid:]
        
        first_rate = sum(1 for r in first_half if r.is_correct) / len(first_half)
        second_rate = sum(1 for r in second_half if r.is_correct) / len(second_half)
        
        if second_rate > first_rate + 0.1:
            return "improving"
        elif second_rate < first_rate - 0.1:
            return "declining"
        else:
            return "stable"
    
    def get_insights_summary(self):
        if len(self.analysis_history) == 0:
            return "No analysis performed yet."
        
        strongest_counts = {}
        weakest_counts = {}
        for analysis in self.analysis_history:
            st = analysis['strongest_topic']
            wt = analysis['weakest_topic']
            strongest_counts[st] = strongest_counts.get(st, 0) + 1
            weakest_counts[wt] = weakest_counts.get(wt, 0) + 1
        
        return {
            'total_analyses': len(self.analysis_history),
            'most_common_strength': max(strongest_counts.items(), key=lambda x: x[1])[0] if strongest_counts else None,
            'most_common_weakness': max(weakest_counts.items(), key=lambda x: x[1])[0] if weakest_counts else None
        }

