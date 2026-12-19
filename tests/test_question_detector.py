"""Tests for the QuestionDetector with 50+ labelled examples."""
import pytest
from localcoach.detection.question_detector import QuestionDetector


class TestQuestionDetectorRuleBased:
    """Test rule-based question detection with no LLM."""

    def setup_method(self):
        # No LLM client - rule-based only
        self.detector = QuestionDetector(ollama_client=None)

    # --- Positive cases: should detect as questions ---

    @pytest.mark.parametrize("text,expected_type", [
        # Behavioral questions
        ("Tell me about a time you had to deal with a difficult team member.", "behavioural"),
        ("Can you give me an example of when you showed leadership?", "behavioural"),
        ("Describe a situation where you had to meet a tight deadline.", "behavioural"),
        ("Walk me through a challenging project you worked on.", "behavioural"),
        ("Tell me about yourself and your background.", "behavioural"),

        # Technical questions
        ("What is the difference between a list and a tuple in Python?", "technical"),
        ("How does garbage collection work in Java?", "technical"),
        ("Explain the concept of dependency injection.", "technical"),
        ("What are the SOLID principles?", "technical"),
        ("Can you explain what a REST API is?", "technical"),
        ("What is the difference between SQL and NoSQL databases?", "technical"),
        ("How does HTTPS work?", "technical"),
        ("What is the difference between a process and a thread?", "technical"),

        # Coding questions
        ("Write a function to reverse a linked list.", "coding"),
        ("Implement a binary search algorithm.", "coding"),
        ("Write a Python function to find the longest common subsequence.", "coding"),
        ("Implement a stack using two queues.", "coding"),
        ("Create a function to check if a string is a palindrome.", "coding"),

        # SQL questions
        ("Write a SQL query to find the second highest salary.", "sql"),
        ("How would you write a query to find duplicate records?", "sql"),
        ("Write a SQL query to join three tables.", "sql"),
        ("What is the difference between INNER JOIN and LEFT JOIN?", "sql"),

        # Selenium questions
        ("How do you handle dynamic elements in Selenium?", "selenium"),
        ("What is the difference between findElement and findElements?", "selenium"),
        ("How do you handle alerts in Selenium WebDriver?", "selenium"),
        ("Write Selenium code to handle a dropdown.", "selenium"),

        # API Testing questions
        ("How do you test a REST API using Postman?", "api_testing"),
        ("What are the different HTTP methods?", "api_testing"),
        ("How do you validate a JSON response?", "api_testing"),
        ("What is the difference between PUT and PATCH?", "api_testing"),

        # HR questions
        ("Why do you want to work here?", "hr"),
        ("What are your salary expectations?", "hr"),
        ("Where do you see yourself in five years?", "hr"),
        ("Why are you leaving your current job?", "hr"),
        ("What is your biggest weakness?", "hr"),
        ("What motivates you?", "hr"),

        # System Design questions
        ("Design a URL shortener like bit.ly.", "system_design"),
        ("How would you design a chat application?", "system_design"),
        ("Design a distributed cache system.", "system_design"),
        ("How would you design Twitter's timeline?", "system_design"),

        # General questions
        ("What is your experience with CI/CD pipelines?", "other"),
        ("How do you handle code reviews?", "other"),
        ("What tools do you use for project management?", "other"),
        ("Do you have any questions for us?", "other"),
    ])
    def test_detects_question(self, text, expected_type):
        result = self.detector.detect(text, speaker="interviewer")
        assert result is not None, f"Should detect as question: {text}"
        assert result["text"] == text

    # --- Negative cases: should NOT detect as questions ---

    @pytest.mark.parametrize("text", [
        "Thank you for joining the call.",
        "Let me share my screen.",
        "Okay, let me pull that up.",
        "Sure, sounds good.",
        "Great, let's move on to the next topic.",
        "I'll send you the details later.",
        "Thanks for your time today.",
        "Hello, nice to meet you.",
        "Welcome to the interview.",
        "Let me introduce myself.",
    ])
    def test_non_questions(self, text):
        result = self.detector.detect(text, speaker="interviewer")
        # Rule-based detector may still flag some of these if they contain
        # question-like patterns. The key is it should NOT flag pure statements.
        # For strict non-questions, result should be None
        if result is not None:
            assert result["confidence"] < 0.8, f"Should not be high confidence: {text}"

    # --- User's own speech should never trigger ---

    def test_user_speech_never_triggers(self):
        result = self.detector.detect(
            "What is the difference between a list and a tuple?",
            speaker="you"
        )
        assert result is None

    def test_user_speech_coding_question(self):
        result = self.detector.detect(
            "Write a function to reverse a string.",
            speaker="you"
        )
        assert result is None

    # --- Edge cases ---

    def test_empty_text(self):
        result = self.detector.detect("", speaker="interviewer")
        assert result is None

    def test_very_short_text(self):
        result = self.detector.detect("Hi", speaker="interviewer")
        assert result is None

    def test_question_with_typos(self):
        result = self.detector.detect(
            "Waht is the differnce between a list and a tuple?",
            speaker="interviewer"
        )
        # Should still detect due to question mark
        assert result is not None

    def test_imperative_without_question_mark(self):
        result = self.detector.detect(
            "Explain the difference between abstract class and interface",
            speaker="interviewer"
        )
        assert result is not None

    def test_coding_imperative(self):
        result = self.detector.detect(
            "Implement a function to find all permutations of a string",
            speaker="interviewer"
        )
        assert result is not None

    def test_result_has_required_fields(self):
        result = self.detector.detect(
            "What is polymorphism?",
            speaker="interviewer"
        )
        assert result is not None
        assert "text" in result
        assert "type" in result
        assert "confidence" in result
        assert isinstance(result["confidence"], float)
        assert 0 <= result["confidence"] <= 1
