"""
RAG Evaluation Module
=====================
Tools for measuring and evaluating RAG system quality.

This module helps students understand how to assess their RAG systems.
"""

import json
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class TestCase:
    """A single test case for RAG evaluation."""
    question: str
    expected_answer: str
    expected_sources: List[str] = None  # File names that should be retrieved
    category: str = "general"


@dataclass
class EvaluationResult:
    """Result of evaluating a single test case."""
    question: str
    expected_answer: str
    actual_answer: str
    sources_retrieved: List[str]
    relevance_score: float  # 0-1, how relevant was the answer
    source_accuracy: float  # 0-1, did we retrieve the right sources
    response_time_ms: float
    passed: bool


class RAGEvaluator:
    """
    Evaluates RAG system performance.
    
    Metrics:
    1. Answer Relevance - Does the answer address the question?
    2. Source Accuracy - Are the right documents being retrieved?
    3. Response Time - How fast is the system?
    4. Faithfulness - Is the answer grounded in the sources?
    """
    
    def __init__(self, rag_system):
        """
        Initialize evaluator with a RAG system.
        
        Args:
            rag_system: A RAG chatbot instance with a .chat() or .ask() method
        """
        self.rag = rag_system
        self.results: List[EvaluationResult] = []
        self.test_cases: List[TestCase] = []
    
    def add_test_case(
        self,
        question: str,
        expected_answer: str,
        expected_sources: List[str] = None,
        category: str = "general"
    ):
        """Add a test case for evaluation."""
        self.test_cases.append(TestCase(
            question=question,
            expected_answer=expected_answer,
            expected_sources=expected_sources or [],
            category=category
        ))
    
    def load_test_cases(self, filepath: str):
        """Load test cases from a JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for tc in data.get("test_cases", []):
            self.add_test_case(
                question=tc["question"],
                expected_answer=tc["expected_answer"],
                expected_sources=tc.get("expected_sources", []),
                category=tc.get("category", "general")
            )
        
        print(f"Loaded {len(self.test_cases)} test cases")
    
    def calculate_relevance(self, expected: str, actual: str) -> float:
        """
        Simple keyword-based relevance scoring.
        
        For production, you'd use an LLM or specialized model.
        This is a simplified version for educational purposes.
        """
        # Normalize texts
        expected_words = set(expected.lower().split())
        actual_words = set(actual.lower().split())
        
        # Remove common words
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'to', 'of', 'and', 'or', 'in', 'on', 'at', 'for', 'with'}
        expected_words -= stopwords
        actual_words -= stopwords
        
        if not expected_words:
            return 0.0
        
        # Calculate overlap
        overlap = len(expected_words & actual_words)
        return min(overlap / len(expected_words), 1.0)
    
    def calculate_source_accuracy(
        self,
        expected_sources: List[str],
        retrieved_sources: List[str]
    ) -> float:
        """Calculate how many expected sources were retrieved."""
        if not expected_sources:
            return 1.0  # No expected sources specified
        
        expected_set = set(s.lower() for s in expected_sources)
        retrieved_set = set(s.lower() for s in retrieved_sources)
        
        matches = len(expected_set & retrieved_set)
        return matches / len(expected_set)
    
    def run_single_test(self, test_case: TestCase) -> EvaluationResult:
        """Run a single test case."""
        import time
        
        start_time = time.time()
        
        # Call the RAG system
        if hasattr(self.rag, 'chat'):
            response = self.rag.chat(test_case.question)
            actual_answer = response.get("answer", "")
            source_docs = response.get("source_documents", [])
        elif hasattr(self.rag, 'ask'):
            response = self.rag.ask(test_case.question)
            if isinstance(response, dict):
                actual_answer = response.get("answer", "")
                source_docs = response.get("sources", [])
            else:
                actual_answer = response
                source_docs = []
        else:
            raise ValueError("RAG system must have .chat() or .ask() method")
        
        response_time = (time.time() - start_time) * 1000
        
        # Extract source file names
        retrieved_sources = []
        for doc in source_docs:
            if hasattr(doc, 'metadata'):
                source = doc.metadata.get('source', '')
            elif isinstance(doc, dict):
                source = doc.get('source', '')
            else:
                source = str(doc)
            retrieved_sources.append(Path(source).name)
        
        # Calculate scores
        relevance = self.calculate_relevance(test_case.expected_answer, actual_answer)
        source_acc = self.calculate_source_accuracy(
            test_case.expected_sources,
            retrieved_sources
        )
        
        # Determine pass/fail (threshold: 0.5 relevance)
        passed = relevance >= 0.5
        
        return EvaluationResult(
            question=test_case.question,
            expected_answer=test_case.expected_answer,
            actual_answer=actual_answer,
            sources_retrieved=retrieved_sources,
            relevance_score=relevance,
            source_accuracy=source_acc,
            response_time_ms=response_time,
            passed=passed
        )
    
    def run_all_tests(self, verbose: bool = True) -> Dict:
        """Run all test cases and return summary."""
        self.results = []
        
        print("\n" + "=" * 60)
        print("   🧪 RUNNING RAG EVALUATION")
        print("=" * 60)
        
        for i, tc in enumerate(self.test_cases, 1):
            if verbose:
                print(f"\n   Test {i}/{len(self.test_cases)}: {tc.question[:50]}...")
            
            result = self.run_single_test(tc)
            self.results.append(result)
            
            if verbose:
                status = "✓ PASS" if result.passed else "✗ FAIL"
                print(f"   {status} | Relevance: {result.relevance_score:.2f} | Time: {result.response_time_ms:.0f}ms")
        
        return self.get_summary()
    
    def get_summary(self) -> Dict:
        """Get evaluation summary statistics."""
        if not self.results:
            return {"error": "No results yet. Run tests first."}
        
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        
        avg_relevance = sum(r.relevance_score for r in self.results) / total
        avg_source_acc = sum(r.source_accuracy for r in self.results) / total
        avg_time = sum(r.response_time_ms for r in self.results) / total
        
        summary = {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total,
            "avg_relevance_score": avg_relevance,
            "avg_source_accuracy": avg_source_acc,
            "avg_response_time_ms": avg_time,
            "timestamp": datetime.now().isoformat()
        }
        
        return summary
    
    def print_report(self):
        """Print a detailed evaluation report."""
        summary = self.get_summary()
        
        print("\n" + "=" * 60)
        print("   📊 EVALUATION REPORT")
        print("=" * 60)
        
        print(f"\n   Overall Results:")
        print(f"   ─────────────────────────────────")
        print(f"   Total Tests:      {summary['total_tests']}")
        print(f"   Passed:           {summary['passed']} ({summary['pass_rate']*100:.1f}%)")
        print(f"   Failed:           {summary['failed']}")
        
        print(f"\n   Quality Metrics:")
        print(f"   ─────────────────────────────────")
        print(f"   Avg Relevance:    {summary['avg_relevance_score']:.2f} / 1.00")
        print(f"   Avg Source Acc:   {summary['avg_source_accuracy']:.2f} / 1.00")
        print(f"   Avg Response:     {summary['avg_response_time_ms']:.0f} ms")
        
        # Show failed tests
        failed = [r for r in self.results if not r.passed]
        if failed:
            print(f"\n   Failed Tests:")
            print(f"   ─────────────────────────────────")
            for r in failed:
                print(f"   ✗ {r.question[:50]}...")
                print(f"     Expected: {r.expected_answer[:50]}...")
                print(f"     Got: {r.actual_answer[:50]}...")
                print()
    
    def save_results(self, filepath: str):
        """Save results to a JSON file."""
        data = {
            "summary": self.get_summary(),
            "results": [asdict(r) for r in self.results]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Results saved to {filepath}")


# ============================================================================
# Sample Test Cases
# ============================================================================

def create_sample_test_cases() -> str:
    """Create sample test cases file."""
    test_cases = {
        "test_cases": [
            {
                "question": "What is the company's remote work policy?",
                "expected_answer": "Employees can work remotely up to 3 days per week. Full remote requires VP approval.",
                "expected_sources": ["hr_policy.txt"],
                "category": "policy"
            },
            {
                "question": "How many PTO days do employees get after 3 years?",
                "expected_answer": "20 days of PTO for employees with 3-5 years of service",
                "expected_sources": ["hr_policy.txt"],
                "category": "benefits"
            },
            {
                "question": "What products does the company offer?",
                "expected_answer": "CloudManager Pro, DataSync, and SecureVault",
                "expected_sources": ["company_info.txt", "product_docs.txt"],
                "category": "products"
            },
            {
                "question": "What is the pricing for CloudManager Pro?",
                "expected_answer": "Starter $99/month, Professional $299/month, Enterprise custom pricing",
                "expected_sources": ["product_docs.txt"],
                "category": "pricing"
            },
            {
                "question": "What are the company core hours?",
                "expected_answer": "Core hours are 10 AM to 3 PM, during which attendance is mandatory",
                "expected_sources": ["hr_policy.txt"],
                "category": "policy"
            }
        ]
    }
    
    filepath = "./test_cases.json"
    with open(filepath, 'w') as f:
        json.dump(test_cases, f, indent=2)
    
    print(f"Created sample test cases: {filepath}")
    return filepath


# ============================================================================
# Demo
# ============================================================================

def demo_evaluation():
    """Demonstrate the evaluation system."""
    print("\n" + "=" * 60)
    print("   🎓 RAG EVALUATION DEMO")
    print("=" * 60)
    
    print("\n   This module shows how to evaluate a RAG system.")
    print("\n   Key Metrics:")
    print("   • Relevance Score: Does the answer match expected content?")
    print("   • Source Accuracy: Are the right documents retrieved?")
    print("   • Response Time: How fast is the system?")
    print("   • Pass Rate: What percentage of tests pass?")
    
    print("\n   To use this with your RAG system:")
    print("   ─────────────────────────────────")
    print("""
    from rag_evaluation import RAGEvaluator, create_sample_test_cases
    from rag_chatbot import RAGChatbot
    
    # Initialize your RAG system
    chatbot = RAGChatbot()
    chatbot.initialize()
    
    # Create evaluator
    evaluator = RAGEvaluator(chatbot)
    
    # Add test cases
    evaluator.add_test_case(
        question="What is the remote work policy?",
        expected_answer="Employees can work remotely 3 days per week",
        expected_sources=["hr_policy.txt"]
    )
    
    # Or load from file
    evaluator.load_test_cases("test_cases.json")
    
    # Run evaluation
    evaluator.run_all_tests()
    evaluator.print_report()
    evaluator.save_results("evaluation_results.json")
    """)
    
    # Create sample test cases file
    create_sample_test_cases()


if __name__ == "__main__":
    demo_evaluation()
