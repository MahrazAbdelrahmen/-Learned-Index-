# Learned Index (RMI) Performance Comparison

This project is a simple implementation of a Learned Index, a Recursive one at that, to try and figure out if it can replace (which is a strong word) traditional models like hash map or B Tree index.

## Features

### Recursive Model Index (RMI) Implementation
Wz have put together a two level RMI, using quantized linear regression models for memory efficiency.

- **Root Model**: This one figures out which leaf segment is appropriate for a given key.
- **Leaf Models**: These models then predict the approximate position within the sorted data for keys inside their respective segments.
- **Error Bounding**: We include maximum error tracking for a localized search (like a binary search) within segments.
- **Dynamic Retraining**: There's also a function to retrain individual leaf segments, letting things adapt to changes in data distribution.

### Traditional Data Structures
We also brought in the classics to compare against:

- **Hash Table**: Implemented with chaining to handle collision resolution.
- **B Tree**: A balanced tree structure that guarantees logarithmic search times.
- **Binary Search**: This is performed on a pre sorted array of keys.

### Performance Benchmarking
This section measures everything: build time, search time (both average and total), and memory usage for all the implemented data structures. It tracks key comparisons to help understand algorithmic efficiency. We even estimate cache lines accessed for a simplified look at cache efficiency and calculate operations per second (throughput).

### SIMD Optimization (AVX2)
We added a SIMD optimized batch prediction function for the RMI. This shows the potential for some significant speedups using modern CPU intrinsics. Both manual gather and the `_mm256_i32gather_ps` versions are provided.

### Data Distribution Analysis
We put these data structures to the test under different key distributions:

- Sequential Data
- Sparse Data with Gaps
- Timestamp like Real World Data

## Why This Project?

Learned indexes are a relatively new and exciting area in database and data structure research. This project is a simple practical demonstration of their core principles and benefits. It highlights:

- How simple machine learning models (like linear regression) can be effectively used as index structures.

## Performance Analysis Conclusions

Based on tests, here are the key conclusions regarding RMI's effectiveness compared to traditional data structures:

### RMI Effectiveness

RMI indexes are most effective under the following conditions:

- **Predictable Data Patterns**: RMI performs its best with data that shows predictable patterns, like sequential or timestamp based distributions. Its model based approach thrives on learnable key distributions.

- **Memory Efficiency**: RMI offers a very compact representation. As shown in the tests, its memory footprint is comparable to a simple sorted array (binary search) and significantly lower than hash tables or B trees, making it a good choice when memory usage is a critical concern.

- **Batch Operations**: RMI benefits immensely from SIMD (Single Instruction, Multiple Data) acceleration for batch operations. The tests showed an 8.67x speedup for SIMD batch prediction over individual predictions, which showcase its potential for massive throughput gains in workloads with high batching.

- **Cache Performance**: RMI generally results in fewer memory accesses during search compared to tree based structures, which can be crucial for optimal cache performance.

### Performance Comparison Highlights

#### Sequential Data:
- **Search Speed**: For purely sequential data, hash tables were the fastest, with RMI performing exceptionally well and coming in a close second. 
- **Memory Usage**: RMI and binary search (sorted array) showed the lowest memory footprints, being highly memory efficient.

#### Sparse Data with Gaps:
- **Search Speed**: Hash tables maintained their lead. RMI's search time and comparisons slightly increased compared to sequential data, in a way it showed that its models required more localized searching due to the gaps, but it still performed competitively.

## Building and Running

### Prerequisites

- A C compiler (e.g., GCC, Clang)
- Make (optional, for convenience)

### Compilation

This is the compile command using GCC for the sake of example: 

```bash
gcc -o learned_index learned_index.c -lm -O3 -march=native -mavx
```