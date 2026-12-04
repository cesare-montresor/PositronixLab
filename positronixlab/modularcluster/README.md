# ModularCluster: Adaptive K-Means Clustering

A flexible, adaptive K-means clustering library (batch and streaming) with multiple distance metrics.

## Quick Start

### Synchronous Clustering

```python
from positronixlab.modularcluster.modularcluster_kmeans import ModularClusterKmeans
import torch

# Create data
data = torch.randn(1000, 128)

# Cluster with automatic K selection
kmeans = ModularClusterKmeans(metric='cosine')
labels = kmeans.fit_predict(data)

print(f"Optimal K: {kmeans.best_k}")
print(f"Quality: {kmeans.best_score:.4f}")
```

### Asynchronous / Plugin-Based Clustering

The pub/sub plugin wrapper (formerly `PluginModularCluster`) moved to the sibling `../AtlasCompose` repo (built on `../parallelazy`); this package only provides the reusable engines. See [MODULARCLUSTER_USAGE.md](../../docs/modularcluster/MODULARCLUSTER_USAGE.md) (section "Integrating with `parallelazy` / `AtlasCompose`").

## Features

- **Adaptive K Selection**: Automatically finds optimal number of clusters using silhouette score
- **Multiple Metrics**: Euclidean and cosine (spherical) distance metrics
- **Batch and Streaming**: `ModularClusterKmeans` (batch), `ModularClusterKmeansStream` and `StreamingClusterTracker` (streaming)
- **Efficient**: FAISS-accelerated KMeans with optional GPU support

## Key Classes

### ModularClusterKmeans

Core synchronous clustering engine.

**Key Methods:**
- `fit(x)` - Fit model with adaptive K selection
- `predict(x)` - Predict labels for new data
- `fit_predict(x)` - Fit and return labels

**Key Attributes:**
- `best_k` - Optimal number of clusters
- `centroids` - Cluster centers
- `labels` - Cluster assignments
- `best_score` - Silhouette score

## Testing

Run the comprehensive test suite:

```bash
# All tests
.venv/bin/pytest tests/modularcluster -v

# Batch K-Means / streaming tests
.venv/bin/pytest tests/modularcluster/test_kmeans.py -v
.venv/bin/pytest tests/modularcluster/test_streaming_kmeans.py -v
```

## Documentation

- [System Architecture](../../docs/modularcluster/MODULARCLUSTER_SYSTEM.md) - Overview, architecture, and detailed guide
- [API Reference](../../docs/modularcluster/MODULARCLUSTER_API.md) - Complete API documentation
- [Usage Guide](../../docs/modularcluster/MODULARCLUSTER_USAGE.md) - Practical examples and patterns

## Common Usage Patterns

### Pattern 1: Multi-Metric Comparison

```python
for metric in ['euclidean', 'cosine']:
    kmeans = ModularClusterKmeans(metric=metric)
    kmeans.fit(data)
    print(f"{metric}: K={kmeans.best_k}, Score={kmeans.best_score:.4f}")
```

### Pattern 2: Constrained K Range

```python
# Force clustering into 5-20 clusters
kmeans = ModularClusterKmeans(k_min=5, k_max=20)
labels = kmeans.fit_predict(data)
```

### Pattern 3: Reusable Model

```python
# Fit on training data
kmeans = ModularClusterKmeans()
kmeans.fit(train_data)

# Reuse for inference on batches
for batch in test_batches:
    labels = kmeans.predict(batch)  # Fast!
```

### Pattern 4: Quality-Based Decisions

```python
kmeans.fit(data)
if kmeans.best_score > 0.3:
    print("Good clustering quality")
else:
    print("Poor clustering, try different metric or data")
```

## Performance

Approximate times on CPU (Intel i7, 1000 samples, 128 dims):
- Euclidean: ~2.5s
- Cosine: ~2.8s

With GPU (NVIDIA V100):
- Euclidean: ~0.8s
- Cosine: ~0.9s

## Dependencies

- `torch` - Tensor operations
- `faiss` - Fast clustering (faiss-cpu or faiss-gpu)
- `scikit-learn` - Silhouette score calculation

Install:
```bash
pip install torch faiss-cpu scikit-learn
```

## Module Structure

```
positronixlab/modularcluster/
├── __init__.py
├── modularcluster_kmeans.py         # Core batch clustering (ModularClusterKmeans)
├── modularcluster_kmeans_stream.py  # Streaming K-Means (ModularClusterKmeansStream)
└── streaming_cluster_tracker.py     # StreamingClusterTracker
```

Tests live in `tests/modularcluster/`; docs in `docs/modularcluster/`.

## Troubleshooting

### Poor Clustering Quality

**Symptoms**: Silhouette score < -0.2

**Solutions**:
1. Normalize embeddings for cosine metric
2. Try different metric (euclidean vs cosine)
3. Verify data is appropriate for clustering
4. Widen K range to find better peaks

### K Selection Seems Wrong

**Solution**: Inspect `silhouette_scores` dict:
```python
for k, score in sorted(kmeans.silhouette_scores.items()):
    print(f"K={k}: {score:.4f}")
```

## Examples

See [MODULARCLUSTER_USAGE.md](../../docs/modularcluster/MODULARCLUSTER_USAGE.md) for:
- Basic adaptive K-Means and metric comparison
- Warm-started sequential clustering (`ModularClusterKmeansStream`)
- Full streaming pipeline (`StreamingClusterTracker`)
- Integrating with `parallelazy` / `AtlasCompose`

## License

Part of PositronixLab project.

