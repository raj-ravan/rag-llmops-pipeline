# RAG concepts

Retrieval-augmented generation (RAG) gives a language model relevant passages from an external knowledge base at question time, which reduces hallucination and allows answers about private data.

Chunking splits documents into passages before indexing. Smaller chunks improve precision, while larger chunks keep more context and can improve recall.

Hybrid search combines dense vector similarity with keyword search such as BM25. Reciprocal rank fusion merges the two ranked lists by summing 1 divided by (k + rank) for each list.

A reranker rescores the retrieved candidates with a cross-encoder that reads the query and passage together. Reranking raises precision at the cost of extra latency.

RAGAS measures RAG quality with faithfulness, answer relevancy, context precision and context recall.
