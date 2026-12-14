# hybrid_search

Lightweight Rust + PyO3 hybrid search engine combining Tantivy BM25 keyword search with i8 scalar-quantized vector search and Reciprocal Rank Fusion (RRF).

## Verified Benchmarks (4 GB RAM Laptop, CPU-only)

- Indexing 10,000 documents (128-dim i8 quantized vectors + BM25): 0.28s
- Hybrid RRF query latency: 1.52 ms

## Python Usage

    pip install maturin
    maturin develop --release

In Python:

    import hybrid_search
    idx = hybrid_search.HybridIndex()
    idx.add(0, "rust quantization and local llm inference", [0.1] * 128)
    idx.commit()
    print(idx.search("rust quantization", [0.1] * 128, top_k=5))
