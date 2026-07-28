"""The evaluation harness: retrieval metrics, an LLM judge, and reporting.

This package is the point of the repository. A RAG demo that only produces
answers cannot tell you whether they are any good; the code here turns answers
into numbers — recall@k, MRR, faithfulness, answer relevance, cost, and latency.
"""
