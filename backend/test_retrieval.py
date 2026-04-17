"""
Test script for BM25 retrieval + prompt building.
Run from the backend/ directory:
    python test_retrieval.py
"""

import sys
import json

sys.path.insert(0, ".")
from retrieval import BM25Retriever

retriever = BM25Retriever("../dataset/Complaint Dataset.csv")

TEST_QUERIES = [
    ("My product arrived late and damaged. Can I get a refund?", ["Returns", "Delivery"]),
    ("I was charged twice for the same order.", ["Payments"]),
    ("The app keeps crashing and I cannot complete checkout.", ["Technical"]),
    ("My coupon code is not working.", ["Offers"]),
    ("Cannot log into my account.", ["Account"]),
    ("My order is stuck in processing.", ["Orders"]),
]

print("=" * 70)
print("BM25 RETRIEVAL TEST")
print("=" * 70)

passed = 0
for complaint, expected_cats in TEST_QUERIES:
    results = retriever.search(complaint, top_k=3)
    retrieved_cats = [r["category"] for r in results]
    top_score = results[0]["score"] if results else 0

    hit = any(cat in retrieved_cats for cat in expected_cats)
    status = "[PASS]" if hit else "[FAIL]"
    if hit:
        passed += 1

    print(f"\n{status} | Query: \"{complaint[:55]}...\"")
    print(f"       Expected: {expected_cats}")
    print(f"       Got:      {retrieved_cats[:3]} (top score: {top_score:.4f})")

print(f"\n{'='*70}")
print(f"Results: {passed}/{len(TEST_QUERIES)} passed")
print("=" * 70)

# Test fallback detection
print("\nFALLBACK DETECTION TEST")
fallback_query = "I want to know about your CEO's salary"
results = retriever.search(fallback_query, top_k=3)
top_score = results[0]["score"] if results else 0
THRESHOLD = 0.5
is_fallback = top_score < THRESHOLD
print(f"Query: \"{fallback_query}\"")
print(f"Top BM25 Score: {top_score:.4f} | Threshold: {THRESHOLD}")
print(f"Fallback triggered: {is_fallback} {'[PASS]' if is_fallback else '[FAIL]'}")
