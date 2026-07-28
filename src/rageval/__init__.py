"""rageval — a retrieval-augmented generation pipeline with a measurable evaluation harness.

The package is deliberately layered so the parts that carry the interesting
engineering — chunking, rank fusion, and metric computation — are pure, typed,
and unit-testable without a database, a network call, or an API key. Heavy
dependencies (sentence-transformers, psycopg, transformers) are imported lazily
inside the modules that need them, so importing the light modules stays cheap.
"""

__version__ = "0.1.0"
