#include "qicf-format.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("=== QICF Format Tests ===\n\n");

    // Test 1: Create empty context and verify defaults
    printf("Test 1: Empty context initialization\n");
    struct qicf_context *ctx = qicf_init_empty();
    assert(ctx != NULL);
    assert(qicf_get_version(ctx) == QICF_VERSION);
    assert(qicf_get_total_blocks(ctx) == 0);
    assert(qicf_get_total_nodes(ctx) == 0);
    assert(qicf_get_context_len(ctx) == 4096);
    assert(qicf_get_embed_dim(ctx) == 4096);
    printf("  version=%u, blocks=%lu, nodes=%lu\n",
           qicf_get_version(ctx),
           (unsigned long)qicf_get_total_blocks(ctx),
           (unsigned long)qicf_get_total_nodes(ctx));

    // Test 2: Set header metadata
    printf("Test 2: Header metadata setters\n");
    qicf_set_model_name(ctx, "test-model-v1");
    qicf_set_author(ctx, "ollasm-core");
    qicf_set_context_len(ctx, 8192);
    qicf_set_embed_dim(ctx, 5120);
    qicf_set_algo_flag(ctx, QICF_ALGO_BIT_ROUTE_SEMANTIC);
    qicf_set_algo_flag(ctx, QICF_ALGO_BIT_ADAPTIVE_QUANT);
    assert(strcmp(qicf_get_model_name(ctx), "test-model-v1") == 0);
    assert(strcmp(qicf_get_author(ctx), "ollasm-core") == 0);
    assert(qicf_get_context_len(ctx) == 8192);
    assert(qicf_get_embed_dim(ctx) == 5120);
    assert(qicf_get_algo_flags(ctx) & QICF_ALGO_BIT_ROUTE_SEMANTIC);
    assert(qicf_get_algo_flags(ctx) & QICF_ALGO_BIT_ADAPTIVE_QUANT);
    printf("  model=%s, author=%s, ctx=%u, embed=%u, flags=0x%lx\n",
           qicf_get_model_name(ctx), qicf_get_author(ctx),
           qicf_get_context_len(ctx), qicf_get_embed_dim(ctx),
           (unsigned long)qicf_get_algo_flags(ctx));

    // Test 3: Add Knowledge Blocks
    printf("Test 3: Knowledge Blocks\n");
    struct qicf_block_info block1;
    memset(&block1, 0, sizeof(block1));
    strcpy(block1.name, "attention");
    strcpy(block1.description, "Self-attention mechanism weights");
    block1.min_coord.x = -10; block1.min_coord.y = -10; block1.min_coord.z = -10;
    block1.max_coord.x = 10;  block1.max_coord.y = 10;  block1.max_coord.z = 10;
    block1.tag_hash = qicf_tag_with_domain(0xABCD1234, QICF_DOMAIN_COGNITIVE);
    uint64_t b1 = qicf_add_block(ctx, &block1);
    assert(b1 == 0);

    struct qicf_block_info block2;
    memset(&block2, 0, sizeof(block2));
    strcpy(block2.name, "ffn");
    strcpy(block2.description, "Feed-forward network weights");
    block2.min_coord.x = -5; block2.min_coord.y = -5; block2.min_coord.z = -5;
    block2.max_coord.x = 5;  block2.max_coord.y = 5;  block2.max_coord.z = 5;
    block2.tag_hash = qicf_tag_with_domain(0x5678EF01, QICF_DOMAIN_LINGUISTIC);
    uint64_t b2 = qicf_add_block(ctx, &block2);
    assert(b2 == 1);

    assert(qicf_get_block_count(ctx) == 2);
    assert(qicf_find_block_by_name(ctx, "attention") == 0);
    assert(qicf_find_block_by_name(ctx, "ffn") == 1);
    assert(qicf_find_block_by_name(ctx, "nonexistent") == -1);
    assert(qicf_find_block_by_tag(ctx, qicf_tag_with_domain(0xABCD1234, QICF_DOMAIN_COGNITIVE)) == 0);
    assert(qicf_find_block_by_tag(ctx, qicf_tag_with_domain(0x5678EF01, QICF_DOMAIN_LINGUISTIC)) == 1);

    struct qicf_block_info retrieved = qicf_get_block(ctx, 0);
    assert(strcmp(retrieved.name, "attention") == 0);
    assert(strcmp(retrieved.description, "Self-attention mechanism weights") == 0);
    printf("  blocks=%lu, attention={tag=0x%lx}, ffn={tag=0x%lx}\n",
           (unsigned long)qicf_get_block_count(ctx),
           (unsigned long)block1.tag_hash,
           (unsigned long)block2.tag_hash);

    // Test 4: Add Core Knowledge Nodes
    printf("Test 4: Core Knowledge Nodes\n");
    float wdata1[32] = {0};
    for (int i = 0; i < 32; i++) wdata1[i] = (float)i * 0.1f;

    struct qicf_node_info node1;
    memset(&node1, 0, sizeof(node1));
    node1.coord.x = 1; node1.coord.y = 2; node1.coord.z = 3;
    node1.tag_hash = 0xAABB0011;
    node1.quant_type = OLM_TYPE_F32;
    node1.n_dims = 1;
    node1.dims[0] = 32;
    node1.data_size = sizeof(wdata1);
    node1.data_offset = (uint64_t)(uintptr_t)wdata1;
    uint64_t n1 = qicf_add_node(ctx, b1, &node1, wdata1, sizeof(wdata1));
    assert(n1 == 0);

    float wdata2[64] = {0};
    for (int i = 0; i < 64; i++) wdata2[i] = (float)(i * 2) * 0.01f;

    struct qicf_node_info node2;
    memset(&node2, 0, sizeof(node2));
    node2.coord.x = -1; node2.coord.y = 0; node2.coord.z = 2;
    node2.tag_hash = 0xAABB0022;
    node2.quant_type = OLM_TYPE_Q4_0;
    node2.n_dims = 2;
    node2.dims[0] = 64; node2.dims[1] = 128;
    uint64_t n2 = qicf_add_node(ctx, b1, &node2, wdata2, sizeof(wdata2));
    assert(n2 == 1);

    float wdata3[16] = {7.0f};
    struct qicf_node_info node3;
    memset(&node3, 0, sizeof(node3));
    node3.coord.x = 4; node3.coord.y = -3; node3.coord.z = 1;
    node3.tag_hash = 0xAABB0033;
    node3.quant_type = OLM_TYPE_F16;
    node3.n_dims = 1;
    node3.dims[0] = 16;
    uint64_t n3 = qicf_add_node(ctx, b2, &node3, wdata3, sizeof(wdata3));
    assert(n3 == 2);

    assert(qicf_get_node_count(ctx) == 3);
    assert(qicf_find_node_by_tag(ctx, 0xAABB0011) == 0);
    assert(qicf_find_node_by_tag(ctx, 0xAABB0022) == 1);
    assert(qicf_find_node_by_tag(ctx, 0xAABB0033) == 2);
    assert(qicf_find_node_by_tag(ctx, 0xDEADBEEF) == -1);
    assert(qicf_find_node_by_coord(ctx, 1, 2, 3) == 0);
    assert(qicf_find_node_by_coord(ctx, -1, 0, 2) == 1);
    assert(qicf_find_node_by_coord(ctx, 4, -3, 1) == 2);
    assert(qicf_find_node_by_coord(ctx, 99, 99, 99) == -1);

    struct qicf_node_info rn1 = qicf_get_node(ctx, 0);
    assert(rn1.tag_hash == 0xAABB0011);
    assert(rn1.coord.x == 1 && rn1.coord.y == 2 && rn1.coord.z == 3);
    assert(rn1.quant_type == OLM_TYPE_F32);
    assert(rn1.n_dims == 1);
    assert(rn1.dims[0] == 32);
    printf("  nodes=%lu, node0={tag=0x%lx, coord=(%d,%d,%d), type=%d}\n",
           (unsigned long)qicf_get_node_count(ctx),
           (unsigned long)rn1.tag_hash,
           rn1.coord.x, rn1.coord.y, rn1.coord.z,
           (int)rn1.quant_type);

    // Test 5: Verify node data content
    printf("Test 5: Node data content\n");
    void *d1 = qicf_get_node_data(ctx, 0);
    assert(d1 != NULL);
    float *f1 = (float *)d1;
    for (int i = 0; i < 32; i++) {
        assert(f1[i] == (float)i * 0.1f);
    }
    printf("  node0 data verified (32 floats)\n");

    void *d2 = qicf_get_node_data(ctx, 2);
    assert(d2 != NULL);
    float *f3 = (float *)d2;
    assert(f3[0] == 7.0f);
    printf("  node2 data verified (16 floats)\n");

    // Test 6: Write QICF file
    printf("Test 6: Write/Read round-trip\n");
    const char *tmpfile = "/tmp/test_qicf.qicf";
    bool wrote = qicf_write_to_file(ctx, tmpfile);
    assert(wrote);
    printf("  wrote to %s\n", tmpfile);

    // Test 7: Read QICF file back
    struct qicf_context *ctx2 = qicf_init_from_file(tmpfile);
    assert(ctx2 != NULL);

    assert(strcmp(qicf_get_model_name(ctx2), "test-model-v1") == 0);
    assert(strcmp(qicf_get_author(ctx2), "ollasm-core") == 0);
    assert(qicf_get_context_len(ctx2) == 8192);
    assert(qicf_get_embed_dim(ctx2) == 5120);
    assert(qicf_get_algo_flags(ctx2) & QICF_ALGO_BIT_ROUTE_SEMANTIC);
    assert(qicf_get_block_count(ctx2) == 2);
    assert(qicf_get_node_count(ctx2) == 3);
    printf("  read back: model=%s, blocks=%lu, nodes=%lu\n",
           qicf_get_model_name(ctx2),
           (unsigned long)qicf_get_block_count(ctx2),
           (unsigned long)qicf_get_node_count(ctx2));

    // Verify blocks
    struct qicf_block_info rblock = qicf_get_block(ctx2, 0);
    assert(strcmp(rblock.name, "attention") == 0);
    assert(strcmp(rblock.description, "Self-attention mechanism weights") == 0);
    assert(rblock.tag_hash == qicf_tag_with_domain(0xABCD1234, QICF_DOMAIN_COGNITIVE));
    assert(qicf_domain_from_tag(rblock.tag_hash) == QICF_DOMAIN_COGNITIVE);

    // Verify nodes
    assert(qicf_find_node_by_tag(ctx2, 0xAABB0011) == 0);
    assert(qicf_find_node_by_coord(ctx2, 1, 2, 3) == 0);

    struct qicf_node_info rnode = qicf_get_node(ctx2, 0);
    assert(rnode.tag_hash == 0xAABB0011);
    assert(rnode.quant_type == OLM_TYPE_F32);
    assert(rnode.dims[0] == 32);
    assert(rnode.data_size == sizeof(wdata1));

    const void *d1r = qicf_get_node_data_const(ctx2, 0);
    assert(d1r != NULL);
    const float *f1r = (const float *)d1r;
    for (int i = 0; i < 32; i++) {
        assert(fabsf(f1r[i] - (float)i * 0.1f) < 0.001f);
    }
    printf("  node data verified after read\n");

    // Test 8: Index tree
    printf("Test 8: Index tree\n");
    uint64_t root = qicf_get_index_tree_root(ctx2);
    printf("  index_tree_root=%lu\n", (unsigned long)root);

    qicf_free(ctx2);

    // Test 9: Edge cases
    printf("Test 9: Edge cases\n");
    struct qicf_context *empty = qicf_init_empty();
    assert(empty != NULL);
    bool wrote_empty = qicf_write_to_file(empty, "/tmp/test_qicf_empty.qicf");
    assert(wrote_empty);
    struct qicf_context *empty2 = qicf_init_from_file("/tmp/test_qicf_empty.qicf");
    assert(empty2 != NULL);
    assert(qicf_get_block_count(empty2) == 0);
    assert(qicf_get_node_count(empty2) == 0);
    qicf_free(empty);
    qicf_free(empty2);

    // Invalid file
    struct qicf_context *bad = qicf_init_from_file("/tmp/nonexistent.qicf");
    assert(bad == NULL);
    printf("  empty file round-trip OK, invalid file returns NULL\n");

    // Cleanup
    remove(tmpfile);
    remove("/tmp/test_qicf_empty.qicf");
    qicf_free(ctx);

    printf("\n=== ALL QICF FORMAT TESTS PASSED ===\n");
    return 0;
}
