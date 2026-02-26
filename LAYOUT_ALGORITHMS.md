# Graph Layout Algorithms Reference

FRACTURE Explorer now supports **20+ graph layout algorithms** from both igraph (fast, C implementation) and NetworkX (Python).

## ⚡ igraph Layouts (Recommended - Fast)

### Force-Directed Layouts
- **igraph: Kamada-Kawai** - Best overall quality, ~15x faster than NetworkX
- **igraph: Fruchterman-Reingold** - Good balance of speed and quality
- **igraph: GraphOpt** - Energy-based spring layout
- **igraph: Davidson-Harel** - High quality simulated annealing

### Large Graph Layouts (Very Fast)
- **igraph: DrL** - Distributed Recursive Layout, excellent for large graphs (1000+ nodes)
- **igraph: LGL** - Large Graph Layout, optimized for speed

### Specialized Layouts
- **igraph: MDS** - Multidimensional Scaling, preserves distances
- **igraph: Sugiyama** - Hierarchical layout for DAGs
- **igraph: Reingold-Tilford** - Tree layout (horizontal)
- **igraph: RT Circular** - Tree layout (circular)

### Simple Layouts
- **igraph: Circle** - Nodes arranged in a circle
- **igraph: Star** - Star-shaped layout
- **igraph: Grid** - Regular grid pattern
- **igraph: Random** - Random positions

## 🐍 NetworkX Layouts (Slower, but traditional)

- **NetworkX: Kamada-Kawai** - Original Python implementation (~15x slower)
- **NetworkX: Fruchterman-Reingold** - Classic force-directed
- **NetworkX: Spring** - Spring layout with customizable parameters
- **NetworkX: Spectral** - Uses graph eigenvalues
- **NetworkX: Circular** - Circular arrangement
- **NetworkX: Shell** - Concentric circles
- **NetworkX: Random** - Random positions

## Performance Comparison (978 nodes)

| Algorithm | igraph | NetworkX | Speedup |
|-----------|--------|----------|---------|
| Kamada-Kawai | 0.46s | 7.2s | **15.6x** |
| Fruchterman-Reingold | ~0.5s | ~3s | **~6x** |
| DrL | ~0.2s | N/A | N/A |

## Recommendations by Use Case

### Best Quality (Smaller graphs <500 nodes)
1. **igraph: Kamada-Kawai** - Best overall
2. **igraph: Davidson-Harel** - Alternative high quality
3. **igraph: GraphOpt** - Energy minimization

### Best for Large Graphs (>1000 nodes)
1. **igraph: DrL** - Fastest for large graphs
2. **igraph: LGL** - Alternative for large graphs
3. **igraph: Fruchterman-Reingold** - Good balance

### Specific Structures
- **Trees**: igraph: Reingold-Tilford (or RT Circular)
- **DAGs/Hierarchies**: igraph: Sugiyama
- **Quick preview**: igraph: Circle or Grid

## Parameters

Most layouts respect the following parameters from the Graph Controls:
- **Scale**: Overall size of the layout
- **Iterations**: Quality vs speed tradeoff (Fruchterman-Reingold only)

## Notes

- **igraph layouts** are implemented in C and are significantly faster
- **NetworkX layouts** are included for backwards compatibility and comparison
- Some layouts (Sugiyama, Reingold-Tilford) require specific graph structures (DAG, tree)
- If a specialized layout fails, it automatically falls back to Kamada-Kawai
