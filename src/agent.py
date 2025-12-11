import numpy as np
from dataclasses import dataclass


@dataclass
class Question:
    id: int
    topic: str
    difficulty: float
    concept: str
    correct_answer: str


@dataclass
class StudentResponse:
    question_id: int
    answer: str
    is_correct: bool
    time_taken: float
    attempts: int


class TutorialAgent:
    def __init__(self, topics, concepts):
        self.topics = topics
        self.concepts = concepts
        self.questions = self._make_questions()
        self.session_history = []
        self.student_progress = {}
        for topic in topics:
            self.student_progress[topic] = 0.0
        
    def _make_questions(self):
        questions = []
        q_id = 0
        for topic in self.topics:
            topic_concepts = self.concepts.get(topic, [])
            for concept in topic_concepts:
                for diff in [0.2, 0.4, 0.6, 0.8]:
                    questions.append(Question(
                        id=q_id, topic=topic, difficulty=diff,
                        concept=concept, correct_answer=f"ans_{q_id}"
                    ))
                    q_id += 1
        return questions
    
    def get_questions_by_difficulty(self, diff_range):
        min_d, max_d = diff_range
        result = []
        for q in self.questions:
            if min_d <= q.difficulty <= max_d:
                result.append(q)
        return result
    
    def record_response(self, response):
        self.session_history.append(response)
        q = None
        for question in self.questions:
            if question.id == response.question_id:
                q = question
                break
        
        if response.is_correct:
            self.student_progress[q.topic] += 0.1
        else:
            self.student_progress[q.topic] = max(0.0, self.student_progress[q.topic] - 0.05)
    
    def get_student_state(self):
        if len(self.session_history) == 0:
            return {
                'total_questions': 0,
                'correct_rate': 0.5,
                'avg_difficulty': 0.5,
                'topic_progress': {t: 0.0 for t in self.topics}
            }
        
        recent = self.session_history[-10:]
        correct_count = sum(1 for r in recent if r.is_correct)
        correct_rate = correct_count / len(recent)
        
        recent_qs = []
        for r in recent:
            for q in self.questions:
                if q.id == r.question_id:
                    recent_qs.append(q)
                    break
        avg_diff = np.mean([q.difficulty for q in recent_qs])
        
        return {
            'total_questions': len(self.session_history),
            'correct_rate': correct_rate,
            'avg_difficulty': avg_diff,
            'topic_progress': self.student_progress.copy()
        }
    
    def reset_session(self):
        self.session_history = []
        for topic in self.topics:
            self.student_progress[topic] = 0.0
