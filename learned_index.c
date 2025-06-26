#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <time.h>
#include <sys/time.h>

// global constants
#define max_segments 1024
#define max_keys 1000000
#define quantization_bits 8
#define quantization_scale (1 << quantization_bits)

// B-tree order
#define btree_order 64

// hash table size
#define hash_size 1048576

// structure definitions

/**
 * @brief Quantized linear model.
 *
 * Storing parameters efficiently.
 */
typedef struct {
    int16_t slope_q;
    int16_t intercept_q;
    float scale;
    int max_error;
    int start_key;
    int end_key;
} quantized_linear_model;

/**
 * @brief Hierarchical RMI structure.
 *
 * Using two levels.
 */
typedef struct {
    quantized_linear_model root_model;
    quantized_linear_model leaf_models[max_segments];
    int num_segments;
    int *sorted_keys;
    int *sorted_values;
    int size;
} rmi_index;

/**
 * @brief Training data point.
 *
 * Preparing data.
 */
typedef struct {
    int key;
    int position;
} training_point;

/**
 * @brief Hash table node.
 *
 * Handling collisions.
 */
typedef struct hash_node {
    int key;
    int value;
    struct hash_node* next;
} hash_node;

/**
 * @brief Hash table structure.
 *
 * Implementing chaining.
 */
typedef struct {
    hash_node* buckets[hash_size];
    int size;
} hash_table;

/**
 * @brief B-tree node.
 *
 * Representing node structure.
 */
typedef struct btree_node {
    int keys[btree_order - 1];
    int values[btree_order - 1];
    struct btree_node* children[btree_order];
    int num_keys;
    int is_leaf;
} btree_node;

/**
 * @brief B-tree structure.
 *
 * Holding root pointer.
 */
typedef struct {
    btree_node* root;
    int size;
} btree;

/**
 * @brief Performance metrics.
 *
 * Collecting statistics.
 */
typedef struct {
    double search_time;
    double memory_usage;
    int cache_misses;
    int comparisons;
} performance_metrics;

// timing utilities

/**
 * @brief Getting time in microseconds.
 *
 * Providing high resolution.
 * @return Current time.
 */
double get_time_microseconds() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000000.0 + tv.tv_usec;
}

// quantization utilities

/**
 * @brief Quantizing float value.
 *
 * Reducing precision.
 * @param value Float to quantize.
 * @param scale Scaling factor.
 * @return Quantized integer.
 */
int16_t quantize_float(float value, float scale) {
    return (int16_t)(value * scale);
}

/**
 * @brief Dequantizing fixed point.
 *
 * Reverting representation.
 * @param value Integer to dequantize.
 * @param scale Scaling factor.
 * @return Dequantized float.
 */
float dequantize_int16(int16_t value, float scale) {
    if (scale == 0.0f) return 0.0f;
    return (float)value / scale;
}

// RMI index functions

/**
 * @brief Training linear model.
 *
 * Calculating slope, intercept.
 * @param points Training data.
 * @param n Number of points.
 * @param model Model to populate.
 */
void train_linear_model(training_point *points, int n, quantized_linear_model *model) {
    if (n <= 1) {
        model->slope_q = 0;
        model->intercept_q = 0;
        model->scale = 1.0f;
        model->max_error = (n == 1) ? 0 : 1;
        model->start_key = (n > 0) ? points[0].key : 0;
        model->end_key = (n > 0) ? points[n-1].key : 0;
        return;
    }

    float sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;
    for (int i = 0; i < n; i++) {
        sum_x += points[i].key;
        sum_y += points[i].position;
        sum_xy += (float)points[i].key * points[i].position;
        sum_x2 += (float)points[i].key * points[i].key;
    }

    float denominator = (n * sum_x2 - sum_x * sum_x);
    float slope;
    float intercept;

    if (fabs(denominator) < 1e-9) {
        slope = 0.0f;
        intercept = sum_y / n;
    } else {
        slope = (n * sum_xy - sum_x * sum_y) / denominator;
        intercept = (sum_y - slope * sum_x) / n;
    }

    float max_val = fmax(fabs(slope), fabs(intercept));
    model->scale = (max_val > 0) ? (float)(quantization_scale / 2.0f) / max_val : 1.0f;

    model->slope_q = quantize_float(slope, model->scale);
    model->intercept_q = quantize_float(intercept, model->scale);

    model->max_error = 0;
    for (int i = 0; i < n; i++) {
        float dequant_slope = dequantize_int16(model->slope_q, model->scale);
        float dequant_intercept = dequantize_int16(model->intercept_q, model->scale);
        float pred = dequant_slope * points[i].key + dequant_intercept;
        int error = abs((int)round(pred) - points[i].position);
        if (error > model->max_error) {
            model->max_error = error;
        }
    }

    model->start_key = points[0].key;
    model->end_key = points[n-1].key;
}

/**
 * @brief Destroying RMI index.
 *
 * Freeing allocated memory.
 * @param index Index to destroy.
 */
void destroy_rmi_index(rmi_index *index) {
    if (index == NULL) return;
    free(index->sorted_keys);
    free(index->sorted_values);
    free(index);
}


/**
 * @brief SIMD batch prediction.
 *
 * Using manual gather.
 * @param index RMI structure.
 * @param keys Keys to predict.
 * @param predictions Output predictions.
 * @param count Number of keys.
 */
void predict_batch_simd(rmi_index *index, int *keys, float *predictions, int count) {
    #ifdef __AVX2__
    for (int i = 0; i < count; i += 8) {
        int remaining = (count - i < 8) ? count - i : 8;

        __m256i keys_vec_i = _mm256_loadu_si256((__m256i*)(keys + i));
        __m256 keys_float = _mm256_cvtepi32_ps(keys_vec_i);

        float root_slope = dequantize_int16(index->root_model.slope_q, index->root_model.scale);
        float root_intercept = dequantize_int16(index->root_model.intercept_q, index->root_model.scale);

        __m256 root_slope_vec = _mm256_set1_ps(root_slope);
        __m256 root_intercept_vec = _mm256_set1_ps(root_intercept);

        __m256 segments_float = _mm256_fmadd_ps(keys_float, root_slope_vec, root_intercept_vec);
        __m256i segments_vec = _mm256_cvtps_epi32(segments_float);

        __m256i zero_vec = _mm256_setzero_si256();
        __m256i max_seg_vec = _mm256_set1_epi32(index->num_segments - 1);
        segments_vec = _mm256_max_epi32(segments_vec, zero_vec);
        segments_vec = _mm256_min_epi32(segments_vec, max_seg_vec);

        int segments[8];
        _mm256_storeu_si256((__m256i*)segments, segments_vec);

        float slopes[8], intercepts[8];

        for (int j = 0; j < remaining; j++) {
            int seg = segments[j];
            slopes[j] = dequantize_int16(index->leaf_models[seg].slope_q, index->leaf_models[seg].scale);
            intercepts[j] = dequantize_int16(index->leaf_models[seg].intercept_q, index->leaf_models[seg].scale);
        }

        __m256 slopes_vec = _mm256_loadu_ps(slopes);
        __m256 intercepts_vec = _mm256_loadu_ps(intercepts);

        __m256 pred_vec = _mm256_fmadd_ps(keys_float, slopes_vec, intercepts_vec);

        _mm256_storeu_ps(predictions + i, pred_vec);
    }
    #else
    for (int i = 0; i < count; i++) {
        float root_slope = dequantize_int16(index->root_model.slope_q, index->root_model.scale);
        float root_intercept = dequantize_int16(index->root_model.intercept_q, index->root_model.scale);
        float pred_segment_float = root_slope * keys[i] + root_intercept;

        int segment = (int)pred_segment_float;
        segment = (segment < 0) ? 0 : (segment >= index->num_segments) ? index->num_segments - 1 : segment;

        quantized_linear_model *leaf = &index->leaf_models[segment];
        float leaf_slope = dequantize_int16(leaf->slope_q, leaf->scale);
        float leaf_intercept = dequantize_int16(leaf->intercept_q, leaf->scale);

        predictions[i] = leaf_slope * keys[i] + leaf_intercept;
    }
    #endif
}

/**
 * @brief SIMD batch prediction.
 * @param index RMI structure.
 * @param keys Keys to predict.
 * @param predictions Output predictions.
 * @param count Number of keys.
 */
void predict_batch_simd_gather(rmi_index *index, int *keys, float *predictions, int count) {
    #ifdef __AVX2__
    float *slope_array = (float*)malloc(index->num_segments * sizeof(float));
    float *intercept_array = (float*)malloc(index->num_segments * sizeof(float));

    if (slope_array == NULL || intercept_array == NULL) {
        fprintf(stderr, "error: allocating gather arrays.\n");
        free(slope_array);
        free(intercept_array);
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < index->num_segments; i++) {
        slope_array[i] = dequantize_int16(index->leaf_models[i].slope_q, index->leaf_models[i].scale);
        intercept_array[i] = dequantize_int16(index->leaf_models[i].intercept_q, index->leaf_models[i].scale);
    }

    for (int i = 0; i < count; i += 8) {
        int remaining = (count - i < 8) ? count - i : 8;

        __m256i keys_vec_i = _mm256_loadu_si256((__m256i*)(keys + i));
        __m256 keys_float = _mm256_cvtepi32_ps(keys_vec_i);

        float root_slope = dequantize_int16(index->root_model.slope_q, index->root_model.scale);
        float root_intercept = dequantize_int16(index->root_model.intercept_q, index->root_model.scale);

        __m256 root_slope_vec = _mm256_set1_ps(root_slope);
        __m256 root_intercept_vec = _mm256_set1_ps(root_intercept);

        __m256 segments_float = _mm256_fmadd_ps(keys_float, root_slope_vec, root_intercept_vec);
        __m256i segments_vec = _mm256_cvtps_epi32(segments_float);

        __m256i zero_vec = _mm256_setzero_si256();
        __m256i max_seg_vec = _mm256_set1_epi32(index->num_segments - 1);
        segments_vec = _mm256_max_epi32(segments_vec, zero_vec);
        segments_vec = _mm256_min_epi32(segments_vec, max_seg_vec);

        __m256i byte_offsets = _mm256_slli_epi32(segments_vec, 2);

        __m256 slopes_vec = _mm256_i32gather_ps(slope_array, byte_offsets, 1);
        __m256 intercepts_vec = _mm256_i32gather_ps(intercept_array, byte_offsets, 1);

        __m256 pred_vec = _mm256_fmadd_ps(keys_float, slopes_vec, intercepts_vec);

        _mm256_storeu_ps(predictions + i, pred_vec);
    }
    free(slope_array);
    free(intercept_array);
    #else
    predict_batch_simd(index, keys, predictions, count);
    #endif
}

/**
 * @brief Initializing and training RMI.
 *
 * Creating two-level structure.
 * @param keys Sorted keys.
 * @param values Corresponding values.
 * @param size Number of pairs.
 * @param num_segments Desired segments.
 * @return New RMI index.
 */
rmi_index* create_rmi_index(int *keys, int *values, int size, int num_segments) {
    rmi_index *index = (rmi_index*)malloc(sizeof(rmi_index));
    if (index == NULL) {
        fprintf(stderr, "error: allocating rmi_index.\n");
        return NULL;
    }

    index->size = size;
    index->num_segments = (num_segments > max_segments) ? max_segments : num_segments;
    index->num_segments = (index->num_segments < 1) ? 1 : index->num_segments;

    index->sorted_keys = (int*)malloc(size * sizeof(int));
    index->sorted_values = (int*)malloc(size * sizeof(int));
    if (index->sorted_keys == NULL || index->sorted_values == NULL) {
        fprintf(stderr, "error: allocating sorted keys/values.\n");
        free(index->sorted_keys);
        free(index->sorted_values);
        free(index);
        return NULL;
    }

    memcpy(index->sorted_keys, keys, size * sizeof(int));
    memcpy(index->sorted_values, values, size * sizeof(int));

    training_point *root_points = (training_point*)malloc(size * sizeof(training_point));
    if (root_points == NULL) {
        fprintf(stderr, "error: allocating root_points.\n");
        destroy_rmi_index(index);
        return NULL;
    }

    for (int i = 0; i < size; i++) {
        int segment = (int)round((float)i * (index->num_segments - 1) / (size - 1));
        if (size == 1) segment = 0;
        root_points[i] = (training_point){keys[i], segment};
    }
    train_linear_model(root_points, size, &index->root_model);
    free(root_points);

    for (int seg = 0; seg < index->num_segments; seg++) {
        int start_idx = (int)round((float)seg * size / index->num_segments);
        int end_idx = (int)round((float)(seg + 1) * size / index->num_segments);
        if (seg == index->num_segments - 1) {
            end_idx = size;
        }

        int seg_size = end_idx - start_idx;

        if (seg_size <= 0) {
            index->leaf_models[seg].slope_q = 0;
            index->leaf_models[seg].intercept_q = 0;
            index->leaf_models[seg].scale = 1.0f;
            index->leaf_models[seg].max_error = 0;
            index->leaf_models[seg].start_key = (start_idx < size) ? keys[start_idx] : 0;
            index->leaf_models[seg].end_key = (end_idx > 0) ? keys[end_idx - 1] : 0;
            continue;
        }

        training_point *leaf_points = (training_point*)malloc(seg_size * sizeof(training_point));
        if (leaf_points == NULL) {
            fprintf(stderr, "error: allocating leaf_points.\n", seg);
            destroy_rmi_index(index);
            return NULL;
        }

        for (int i = 0; i < seg_size; i++) {
            leaf_points[i] = (training_point){keys[start_idx + i], start_idx + i};
        }

        train_linear_model(leaf_points, seg_size, &index->leaf_models[seg]);
        free(leaf_points);
    }

    return index;
}

/**
 * @brief Searching RMI index.
 *
 * Predicting and searching.
 * @param index RMI structure.
 * @param target_key Key to search.
 * @param comparisons Comparison count.
 * @return Value or -1.
 */
int rmi_search(rmi_index *index, int target_key, int *comparisons) {
    (*comparisons)++;
    float pred_segment_float = dequantize_int16(index->root_model.slope_q, index->root_model.scale) * target_key +
    dequantize_int16(index->root_model.intercept_q, index->root_model.scale);

    int segment = (int)round(pred_segment_float);
    segment = (segment < 0) ? 0 : (segment >= index->num_segments) ? index->num_segments - 1 : segment;

    quantized_linear_model *leaf = &index->leaf_models[segment];
    float pred_pos_float = dequantize_int16(leaf->slope_q, leaf->scale) * target_key +
    dequantize_int16(leaf->intercept_q, leaf->scale);
    int predicted_pos = (int)round(pred_pos_float);

    int search_start = predicted_pos - leaf->max_error - 1;
    int search_end = predicted_pos + leaf->max_error + 1;

    search_start = (search_start < 0) ? 0 : search_start;
    search_end = (search_end >= index->size) ? index->size - 1 : search_end;

    while (search_start <= search_end) {
        int mid = search_start + (search_end - search_start) / 2;
        (*comparisons)++;

        if (mid < 0 || mid >= index->size) {
            break;
        }

        if (index->sorted_keys[mid] == target_key) {
            return index->sorted_values[mid];
        } else if (index->sorted_keys[mid] < target_key) {
            search_start = mid + 1;
        } else {
            search_end = mid - 1;
        }
    }

    return -1;
}

/**
 * @brief Retraining segment model.
 *
 * Adapting to changes.
 * @param index RMI structure.
 * @param segment_id Segment to retrain.
 */
void retrain_segment(rmi_index *index, int segment_id) {
    if (segment_id < 0 || segment_id >= index->num_segments) {
        fprintf(stderr, "warning: invalid segment id.\n", segment_id);
        return;
    }

    int start_idx = (int)round((float)segment_id * index->size / index->num_segments);
    int end_idx = (int)round((float)(segment_id + 1) * index->size / index->num_segments);
    if (segment_id == index->num_segments - 1) {
        end_idx = index->size;
    }
    int seg_size = end_idx - start_idx;

    if (seg_size <= 0) {
        fprintf(stderr, "info: segment empty.\n", segment_id);
        return;
    }

    training_point *points = (training_point*)malloc(seg_size * sizeof(training_point));
    if (points == NULL) {
        fprintf(stderr, "error: allocating retraining points.\n", segment_id);
        return;
    }

    for (int i = 0; i < seg_size; i++) {
        points[i] = (training_point){index->sorted_keys[start_idx + i], start_idx + i};
    }

    train_linear_model(points, seg_size, &index->leaf_models[segment_id]);
    free(points);

    printf("retrained segment %d with %d points.\n", segment_id, seg_size);
}


// hash table functions

/**
 * @brief Hashing integer keys.
 *
 * Using modulo operation.
 * @param key Key to hash.
 * @return Hash bucket index.
 */
unsigned int hash_function(int key) {
    return (unsigned int)key & (hash_size - 1);
}

/**
 * @brief Creating hash table.
 *
 * Initializing new table.
 * @return New hash_table.
 */
hash_table* create_hash_table() {
    hash_table* table = (hash_table*)malloc(sizeof(hash_table));
    if (table == NULL) {
        fprintf(stderr, "error: allocating hash_table.\n");
        return NULL;
    }
    for (int i = 0; i < hash_size; i++) {
        table->buckets[i] = NULL;
    }
    table->size = 0;
    return table;
}

/**
 * @brief Inserting key-value pair.
 *
 * Handling collisions.
 * @param table Hash table.
 * @param key Key to insert.
 * @param value Value for key.
 */
void hash_insert(hash_table* table, int key, int value) {
    if (table == NULL) {
        fprintf(stderr, "error: null table input.\n");
        return;
    }
    unsigned int index = hash_function(key);
    hash_node* new_node = (hash_node*)malloc(sizeof(hash_node));
    if (new_node == NULL) {
        fprintf(stderr, "error: allocating hash_node.\n");
        return;
    }
    new_node->key = key;
    new_node->value = value;
    new_node->next = table->buckets[index];
    table->buckets[index] = new_node;
    table->size++;
}

/**
 * @brief Searching hash table.
 *
 * Traversing linked list.
 * @param table Hash table.
 * @param key Key to search.
 * @param comparisons Comparison count.
 * @return Value or -1.
 */
int hash_search(hash_table* table, int key, int *comparisons) {
    if (table == NULL) {
        fprintf(stderr, "error: null table input.\n");
        return -1;
    }
    unsigned int index = hash_function(key);
    hash_node* current = table->buckets[index];
    while (current != NULL) {
        (*comparisons)++;
        if (current->key == key) {
            return current->value;
        }
        current = current->next;
    }
    return -1;
}

/**
 * @brief Destroying hash table.
 *
 * Freeing all memory.
 * @param table Table to destroy.
 */
void destroy_hash_table(hash_table* table) {
    if (table == NULL) return;
    for (int i = 0; i < hash_size; i++) {
        hash_node* current = table->buckets[i];
        while (current != NULL) {
            hash_node* temp = current;
            current = current->next;
            free(temp);
        }
    }
    free(table);
}

// binary search implementation

/**
 * @brief Performing binary search.
 *
 * Searching sorted array.
 * @param keys Sorted keys.
 * @param values Corresponding values.
 * @param size Number of elements.
 * @param target Key to search.
 * @param comparisons Comparison count.
 * @return Value or -1.
 */
int binary_search(int *keys, int *values, int size, int target, int *comparisons) {
    int left = 0, right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        (*comparisons)++;
        if (keys[mid] == target) {
            return values[mid];
        } else if (keys[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return -1;
}

// b-tree implementation

/**
 * @brief Creating B-tree node.
 *
 * Initializing new node.
 * @param is_leaf Leaf flag.
 * @return New btree_node.
 */
btree_node* create_btree_node(int is_leaf) {
    btree_node* node = (btree_node*)malloc(sizeof(btree_node));
    if (node == NULL) {
        fprintf(stderr, "error: allocating btree_node.\n");
        return NULL;
    }
    node->num_keys = 0;
    node->is_leaf = is_leaf;
    for (int i = 0; i < btree_order; i++) {
        node->children[i] = NULL;
    }
    return node;
}

/**
 * @brief Creating B-tree.
 *
 * Initializing new tree.
 * @return New btree.
 */
btree* create_btree() {
    btree* tree = (btree*)malloc(sizeof(btree));
    if (tree == NULL) {
        fprintf(stderr, "error: allocating btree.\n");
        return NULL;
    }
    tree->root = create_btree_node(1);
    if (tree->root == NULL) {
        free(tree);
        return NULL;
    }
    tree->size = 0;
    return tree;
}

/**
 * @brief Searching B-tree node.
 *
 * Recursive helper function.
 * @param node Node to search.
 * @param key Key to search.
 * @param comparisons Comparison count.
 * @return Value or -1.
 */
int btree_search_node(btree_node* node, int key, int *comparisons) {
    if (node == NULL) return -1;

    int i = 0;
    while (i < node->num_keys && key > node->keys[i]) {
        (*comparisons)++;
        i++;
    }

    if (i < node->num_keys && key == node->keys[i]) {
        (*comparisons)++;
        return node->values[i];
    }

    if (node->is_leaf) {
        return -1;
    }

    return btree_search_node(node->children[i], key, comparisons);
}

/**
 * @brief Searching B-tree.
 *
 * Public search interface.
 * @param tree Btree structure.
 * @param key Key to search.
 * @param comparisons Comparison count.
 * @return Value or -1.
 */
int btree_search(btree* tree, int key, int *comparisons) {
    if (tree == NULL) {
        fprintf(stderr, "error: null tree input.\n");
        return -1;
    }
    return btree_search_node(tree->root, key, comparisons);
}

/**
 * @brief Splitting child node.
 *
 * Promoting key to parent.
 * @param parent Parent node.
 * @param i Child index.
 * @param child Full child.
 */
void btree_split_child(btree_node* parent, int i, btree_node* child) {
    btree_node* new_node = create_btree_node(child->is_leaf);
    if (new_node == NULL) {
        fprintf(stderr, "error: creating new node.\n");
        exit(EXIT_FAILURE);
    }

    new_node->num_keys = btree_order / 2 - 1;

    for (int j = 0; j < new_node->num_keys; j++) {
        new_node->keys[j] = child->keys[j + btree_order / 2];
        new_node->values[j] = child->values[j + btree_order / 2];
    }

    if (!child->is_leaf) {
        for (int j = 0; j < btree_order / 2; j++) {
            new_node->children[j] = child->children[j + btree_order / 2];
        }
    }

    child->num_keys = btree_order / 2 - 1;

    for (int j = parent->num_keys; j >= i + 1; j--) {
        parent->children[j + 1] = parent->children[j];
    }
    parent->children[i + 1] = new_node;

    for (int j = parent->num_keys - 1; j >= i; j--) {
        parent->keys[j + 1] = parent->keys[j];
        parent->values[j + 1] = parent->values[j];
    }

    parent->keys[i] = child->keys[btree_order / 2 - 1];
    parent->values[i] = child->values[btree_order / 2 - 1];
    parent->num_keys++;
}

/**
 * @brief Inserting non-full node.
 *
 * Recursive helper function.
 * @param node Node to insert.
 * @param key Key to insert.
 * @param value Value for key.
 */
void btree_insert_non_full(btree_node* node, int key, int value) {
    int i = node->num_keys - 1;

    if (node->is_leaf) {
        while (i >= 0 && node->keys[i] > key) {
            node->keys[i + 1] = node->keys[i];
            node->values[i + 1] = node->values[i];
            i--;
        }
        node->keys[i + 1] = key;
        node->values[i + 1] = value;
        node->num_keys++;
    } else {
        while (i >= 0 && node->keys[i] > key) {
            i--;
        }
        i++;

        if (node->children[i]->num_keys == btree_order - 1) {
            btree_split_child(node, i, node->children[i]);
            if (key > node->keys[i]) {
                i++;
            }
        }
        btree_insert_non_full(node->children[i], key, value);
    }
}

/**
 * @brief Inserting B-tree.
 *
 * Public insert interface.
 * @param tree Btree structure.
 * @param key Key to insert.
 * @param value Value for key.
 */
void btree_insert(btree* tree, int key, int value) {
    if (tree == NULL) {
        fprintf(stderr, "error: null tree input.\n");
        return;
    }

    btree_node* root = tree->root;
    if (root->num_keys == btree_order - 1) {
        btree_node* new_root = create_btree_node(0);
        if (new_root == NULL) {
            fprintf(stderr, "error: creating new root.\n");
            exit(EXIT_FAILURE);
        }
        new_root->children[0] = root;
        tree->root = new_root;
        btree_split_child(new_root, 0, root);
        btree_insert_non_full(new_root, key, value);
    } else {
        btree_insert_non_full(root, key, value);
    }
    tree->size++;
}

/**
 * @brief Destroying B-tree node.
 *
 * Recursively freeing nodes.
 * @param node Node to free.
 */
void destroy_btree_node(btree_node* node) {
    if (node == NULL) return;
    if (!node->is_leaf) {
        for (int i = 0; i <= node->num_keys; i++) {
            destroy_btree_node(node->children[i]);
        }
    }
    free(node);
}

/**
 * @brief Destroying B-tree.
 *
 * Freeing all memory.
 * @param tree Tree to destroy.
 */
void destroy_btree(btree* tree) {
    if (tree == NULL) return;
    destroy_btree_node(tree->root);
    free(tree);
}

// memory usage calculation functions

/**
 * @brief Calculating RMI memory.
 *
 * Estimating memory usage.
 * @param index RMI index.
 * @return Total memory in bytes.
 */
size_t calculate_rmi_memory(rmi_index* index) {
    if (index == NULL) return 0;
    size_t total = sizeof(rmi_index);
    total += index->size * sizeof(int) * 2;
    total += index->num_segments * sizeof(quantized_linear_model);
    return total;
}

/**
 * @brief Calculating hash memory.
 *
 * Estimating memory usage.
 * @param table Hash table.
 * @return Total memory in bytes.
 */
size_t calculate_hash_memory(hash_table* table) {
    if (table == NULL) return 0;
    size_t total = sizeof(hash_table);
    for (int i = 0; i < hash_size; i++) {
        hash_node* current = table->buckets[i];
        while (current != NULL) {
            total += sizeof(hash_node);
            current = current->next;
        }
    }
    return total;
}

/**
 * @brief Calculating binary memory.
 *
 * Estimating memory usage.
 * @param size Number of pairs.
 * @return Total memory in bytes.
 */
size_t calculate_binary_memory(int size) {
    return (size_t)size * sizeof(int) * 2;
}

/**
 * @brief Calculating B-tree node memory.
 *
 * Recursively summing nodes.
 * @param node Current node.
 * @return Subtree memory.
 */
size_t calculate_btree_node_memory(btree_node* node) {
    if (node == NULL) return 0;
    size_t node_mem = sizeof(btree_node);
    if (!node->is_leaf) {
        for (int i = 0; i <= node->num_keys; i++) {
            node_mem += calculate_btree_node_memory(node->children[i]);
        }
    }
    return node_mem;
}

/**
 * @brief Calculating B-tree memory.
 *
 * Estimating total memory.
 * @param tree Btree structure.
 * @return Total memory in bytes.
 */
size_t calculate_btree_memory(btree* tree) {
    if (tree == NULL) return 0;
    size_t total = sizeof(btree);
    total += calculate_btree_node_memory(tree->root);
    return total;
}

// cache efficiency simulation

/**
 * @brief Simulating cache accesses.
 *
 * Estimating cache misses.
 * @param comparisons Comparisons performed.
 * @param data_access_pattern Heuristic factor.
 * @return Estimated cache lines.
 */
int simulate_cache_accesses(int comparisons, float data_access_pattern) {
    return (int)round(1 + (float)comparisons * data_access_pattern);
}


// comprehensive performance test

/**
 * @brief Running comprehensive test.
 *
 * Measuring performance metrics.
 * @param keys Sorted keys.
 * @param values Corresponding values.
 * @param data_size Dataset size.
 * @param test_keys Keys to search.
 * @param num_tests Number of queries.
 */
void run_comprehensive_test(int *keys, int *values, int data_size, int *test_keys, int num_tests) {
    printf("\n=== comprehensive performance comparison ===\n");
    printf("data size: %d entries\n", data_size);
    printf("test queries: %d lookups\n\n", num_tests);

    printf("building data structures...\n");

    double start_time = get_time_microseconds();
    int rmi_num_segments = (int)sqrt(data_size);
    if (rmi_num_segments < 1) rmi_num_segments = 1;
    if (rmi_num_segments > max_segments) rmi_num_segments = max_segments;

    rmi_index* rmi = create_rmi_index(keys, values, data_size, rmi_num_segments);
    if (rmi == NULL) {
        fprintf(stderr, "error: rmi creation failed.\n");
        return;
    }
    double rmi_build_time = get_time_microseconds() - start_time;

    start_time = get_time_microseconds();
    hash_table* hash_table_instance = create_hash_table();
    if (hash_table_instance == NULL) {
        fprintf(stderr, "error: hash table creation failed.\n");
        destroy_rmi_index(rmi);
        return;
    }
    for (int i = 0; i < data_size; i++) {
        hash_insert(hash_table_instance, keys[i], values[i]);
    }
    double hash_build_time = get_time_microseconds() - start_time;

    start_time = get_time_microseconds();
    btree* btree_instance = create_btree();
    if (btree_instance == NULL) {
        fprintf(stderr, "error: b-tree creation failed.\n");
        destroy_rmi_index(rmi);
        destroy_hash_table(hash_table_instance);
        return;
    }
    for (int i = 0; i < data_size; i++) {
        btree_insert(btree_instance, keys[i], values[i]);
    }
    double btree_build_time = get_time_microseconds() - start_time;

    printf("build times:\n");
    printf("  rmi index: %.2f ms\n", rmi_build_time / 1000.0);
    printf("  hash table: %.2f ms\n", hash_build_time / 1000.0);
    printf("  b-tree: %.2f ms\n", btree_build_time / 1000.0);
    printf("  binary search: 0.00 ms\n\n");

    printf("memory usage:\n");
    printf("  rmi index: %.2f mb\n", calculate_rmi_memory(rmi) / (1024.0 * 1024.0));
    printf("  hash table: %.2f mb\n", calculate_hash_memory(hash_table_instance) / (1024.0 * 1024.0));
    printf("  binary search: %.2f mb\n", calculate_binary_memory(data_size) / (1024.0 * 1024.0));
    printf("  b-tree: %.2f mb\n\n", calculate_btree_memory(btree_instance) / (1024.0 * 1024.0));

    printf("search performance:\n");

    int rmi_comparisons = 0, rmi_found = 0;
    start_time = get_time_microseconds();
    for (int i = 0; i < num_tests; i++) {
        int result = rmi_search(rmi, test_keys[i], &rmi_comparisons);
        if (result != -1) rmi_found++;
    }
    double rmi_search_time = get_time_microseconds() - start_time;

    int hash_comparisons = 0, hash_found = 0;
    start_time = get_time_microseconds();
    for (int i = 0; i < num_tests; i++) {
        int result = hash_search(hash_table_instance, test_keys[i], &hash_comparisons);
        if (result != -1) hash_found++;
    }
    double hash_search_time = get_time_microseconds() - start_time;

    int binary_comparisons = 0, binary_found = 0;
    start_time = get_time_microseconds();
    for (int i = 0; i < num_tests; i++) {
        int result = binary_search(keys, values, data_size, test_keys[i], &binary_comparisons);
        if (result != -1) binary_found++;
    }
    double binary_search_time = get_time_microseconds() - start_time;

    int btree_comparisons = 0, btree_found = 0;
    start_time = get_time_microseconds();
    for (int i = 0; i < num_tests; i++) {
        int result = btree_search(btree_instance, test_keys[i], &btree_comparisons);
        if (result != -1) btree_found++;
    }
    double btree_search_time = get_time_microseconds() - start_time;

    printf("method              | avg time (μs) | total time (ms) | comparisons | found | throughput (ops/sec) | estimated cache lines\n");
    printf("--------------------|---------------|-----------------|-------------|-------|----------------------|-----------------------\n");

    printf("rmi index           | %13.2f | %15.2f | %11d | %5d | %20.0f | %21d\n",
           rmi_search_time / num_tests, rmi_search_time / 1000.0,
           rmi_comparisons, rmi_found, num_tests / (rmi_search_time / 1000000.0),
           simulate_cache_accesses(rmi_comparisons, 0.25f));

    printf("hash table          | %13.2f | %15.2f | %11d | %5d | %20.0f | %21d\n",
           hash_search_time / num_tests, hash_search_time / 1000.0,
           hash_comparisons, hash_found, num_tests / (hash_search_time / 1000000.0),
           simulate_cache_accesses(hash_comparisons, 1.0f));

    printf("binary search       | %13.2f | %15.2f | %11d | %5d | %20.0f | %21d\n",
           binary_search_time / num_tests, binary_search_time / 1000.0,
           binary_comparisons, binary_found, num_tests / (binary_search_time / 1000000.0),
           simulate_cache_accesses(binary_comparisons, 0.125f));

    printf("b-tree              | %13.2f | %15.2f | %11d | %5d | %20.0f | %21d\n",
           btree_search_time / num_tests, btree_search_time / 1000.0,
           btree_comparisons, btree_found, num_tests / (btree_search_time / 1000000.0),
           simulate_cache_accesses(btree_comparisons, 0.2f));

    printf("\ncomparisons per lookup:\n");
    printf("  rmi index: %.2f\n", (double)rmi_comparisons / num_tests);
    printf("  hash table: %.2f\n", (double)hash_comparisons / num_tests);
    printf("  binary search: %.2f\n", (double)binary_comparisons / num_tests);
    printf("  b-tree: %.2f\n", (double)btree_comparisons / num_tests);

    printf("\n=== efficiency analysis ===\n");
    double rmi_throughput = num_tests / (rmi_search_time / 1000000.0);
    double hash_throughput = num_tests / (hash_search_time / 1000000.0);
    double binary_throughput = num_tests / (binary_search_time / 1000000.0);
    double btree_throughput = num_tests / (btree_search_time / 1000000.0);

    printf("rmi vs hash table: %.2fx %s\n",
           rmi_throughput > hash_throughput ? rmi_throughput / hash_throughput : hash_throughput / rmi_throughput,
           rmi_throughput > hash_throughput ? "faster" : "slower");
    printf("rmi vs binary search: %.2fx %s\n",
           rmi_throughput > binary_throughput ? rmi_throughput / binary_throughput : binary_throughput / rmi_throughput,
           rmi_throughput > binary_throughput ? "faster" : "slower");
    printf("rmi vs b-tree: %.2fx %s\n",
           rmi_throughput > btree_throughput ? rmi_throughput / btree_throughput : btree_throughput / rmi_throughput,
           rmi_throughput > btree_throughput ? "faster" : "slower");

    printf("\nmemory efficiency (bytes per key-value pair):\n");
    printf("  rmi index: %.2f\n", (double)calculate_rmi_memory(rmi) / data_size);
    printf("  hash table: %.2f\n", (double)calculate_hash_memory(hash_table_instance) / data_size);
    printf("  binary search: %.2f\n", (double)calculate_binary_memory(data_size) / data_size);
    printf("  b-tree: %.2f\n", (double)calculate_btree_memory(btree_instance) / data_size);

    destroy_rmi_index(rmi);
    destroy_hash_table(hash_table_instance);
    destroy_btree(btree_instance);
}

// different data distribution tests

/**
 * @brief Testing data distributions.
 *
 * Observing impact.
 */
void test_different_distributions() {
    printf("\n=== testing different data distributions ===\n");

    const int size = 1900000;
    const int num_tests = 10000;
    int *keys = (int*)malloc(size * sizeof(int));
    int *values = (int*)malloc(size * sizeof(int));
    int *test_keys = (int*)malloc(num_tests * sizeof(int));

    if (keys == NULL || values == NULL || test_keys == NULL) {
        fprintf(stderr, "error: allocating distribution memory.\n");
        free(keys); free(values); free(test_keys);
        exit(EXIT_FAILURE);
    }

    printf("\n1. sequential data distribution:\n");
    for (int i = 0; i < size; i++) {
        keys[i] = i;
        values[i] = i * 2;
    }
    for (int i = 0; i < num_tests; i++) {
        test_keys[i] = rand() % size;
    }
    run_comprehensive_test(keys, values, size, test_keys, num_tests);

    printf("\n2. sparse data with gaps:\n");
    for (int i = 0; i < size; i++) {
        keys[i] = i * 10 + (rand() % 5);
        values[i] = i * 3;
    }
    for (int i = 0; i < num_tests; i++) {
        test_keys[i] = keys[rand() % size];
    }
    run_comprehensive_test(keys, values, size, test_keys, num_tests);

    printf("\n3. timestamp-like data:\n");
    int base_timestamp = 1640995200;
    for (int i = 0; i < size; i++) {
        keys[i] = base_timestamp + i * 60 + (rand() % 30);
        values[i] = i;
    }
    for (int i = 0; i < num_tests; i++) {
        test_keys[i] = keys[rand() % size];
    }
    run_comprehensive_test(keys, values, size, test_keys, num_tests);

    free(keys);
    free(values);
    free(test_keys);
}

/**
 * @brief Testing batch operations.
 *
 * Demonstrating SIMD speedup.
 */
void test_batch_operations() {
    printf("\n=== batch operations performance ===\n");

    const int size = 10000000;
    const int batch_size = 1000;
    int *keys = (int*)malloc(size * sizeof(int));
    int *values = (int*)malloc(size * sizeof(int));

    if (keys == NULL || values == NULL) {
        fprintf(stderr, "error: allocating batch test data.\n");
        free(keys); free(values);
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < size; i++) {
        keys[i] = i * 2;
        values[i] = i * 3;
    }

    rmi_index* rmi = create_rmi_index(keys, values, size, 100);
    if (rmi == NULL) {
        fprintf(stderr, "error: rmi creation failed.\n");
        free(keys); free(values);
        return;
    }

    int *batch_keys = (int*)malloc(batch_size * sizeof(int));
    float *predictions = (float*)malloc(batch_size * sizeof(float));

    if (batch_keys == NULL || predictions == NULL) {
        fprintf(stderr, "error: allocating batch test arrays.\n");
        free(keys); free(values); free(batch_keys); free(predictions);
        destroy_rmi_index(rmi);
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < batch_size; i++) {
        batch_keys[i] = keys[rand() % size];
    }

    double start_time = get_time_microseconds();
    predict_batch_simd(rmi, batch_keys, predictions, batch_size);
    double simd_time = get_time_microseconds() - start_time;

    start_time = get_time_microseconds();
    int dummy_comparisons = 0;
    for (int i = 0; i < batch_size; i++) {
        rmi_search(rmi, batch_keys[i], &dummy_comparisons);
    }
    double individual_time = get_time_microseconds() - start_time;

    printf("batch size: %d operations\n", batch_size);
    printf("simd batch prediction: %.2f ms (%.2f μs per operation)\n",
           simd_time / 1000.0, simd_time / batch_size);
    printf("individual predictions: %.2f ms (%.2f μs per operation)\n",
           individual_time / 1000.0, individual_time / batch_size);
    printf("simd speedup: %.2fx\n", individual_time / simd_time);

    free(keys);
    free(values);
    free(batch_keys);
    free(predictions);
    destroy_rmi_index(rmi);
}

/**
 * @brief Main function.
 *
 * Running analysis.
 * @return 0 on success.
 */
int main() {
    srand((unsigned int)time(NULL));

    printf("=== rmi performance analysis ===\n");
    printf("testing learned indexes\n");

    test_different_distributions();

    test_batch_operations();

    return 0;
}

