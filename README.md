# HNSW Approximate Nearest-Neighbor Search

> A from-scratch C++ implementation of Hierarchical Navigable Small World
> graphs for approximate nearest-neighbor (ANN) search.

This project builds a cosine-distance HNSW index over normalized GloVe word
embeddings and compares its accuracy and performance with FAISS HNSW.

## Features

- Multi-layer HNSW graph construction
- Cosine-distance search using normalized embeddings
- Diversity-aware neighbor selection
- Configurable graph connectivity and search beam width
- Brute-force ground-truth evaluation
- Recall and QPS comparison against FAISS

## Repository layout

```text
.
├── hnsw_compare.cpp       # HNSW implementation and benchmark
├── Makefile               # Build configuration
├── README.md
└── data/
    ├── .gitkeep
    └── glove.6B.300d.txt  # Add this file locally
```

The dataset is intentionally excluded from this repository/archive because it
is approximately 1 GB.

## Requirements

- macOS
- `clang++` with C++17 support
- FAISS
- OpenMP (`libomp`)
- Approximately 2–3 GB of available memory for the 300d benchmark

The included `Makefile` assumes Homebrew packages are installed under
`/opt/homebrew`.

Install the dependencies with:

```bash
brew install faiss libomp
```

## Build

```bash
make
```

This creates the `hnsw_compare` executable.

## Run the benchmark

```bash
./hnsw_compare
```

The benchmark reads `data/glove.6B.300d.txt`.

The benchmark performs the following steps:

1. Loads the GloVe 300d dataset from `data/`.
2. Builds the custom HNSW index.
3. Computes exact nearest neighbors using brute force.
4. Reports custom Recall@10 and QPS.
5. Builds a FAISS HNSW index.
6. Reports FAISS recall and QPS for several `ef_search` values.

The program allows up to 1,000,000 vectors and loads the complete 300d file,
which normally contains approximately 400,000 vectors.

## Results

Measured on the original benchmark run:

| Metric | Custom HNSW | FAISS HNSW |
| --- | ---: | ---: |
| Dataset | 400K × 300d | 400K × 300d |
| Build time | 103.3 s | 87.0 s |
| Recall@10, `ef=100` | — | 88.66% |
| Recall@10, `ef=200` | — | 90.91% |
| Recall@10, `ef=400` | 94.59% | 93.40% |

The custom implementation reported 120 QPS. This number includes brute-force
ground-truth calculation and is therefore not directly comparable with the
FAISS QPS measurements, which time search only.

## Implementation notes

- Vectors are L2-normalized before indexing.
- Search distance is `1 - dot_product`.
- `M` controls the maximum graph connectivity.
- `ef_candidates` controls the construction search width.
- `ef_search` controls the query-time search width.
- Higher `ef_search` generally improves recall at the cost of latency.

## Data

Download the GloVe 6B dataset from the
[GloVe project](https://nlp.stanford.edu/projects/glove/), then place the
300-dimensional file at `data/glove.6B.300d.txt`.

```bash
cd data
curl -LO https://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip glove.6B.300d.txt
rm glove.6B.zip
cd ..
```

Alternatively, copy an existing file:

```bash
cp /path/to/glove.6B.300d.txt data/
```

The other GloVe dimensions (`50d`, `100d`, and `200d`) may also be placed in
`data/` for experiments, but the current executable uses `300d`.

## Clean up

```bash
make clean
```

## License

MIT
