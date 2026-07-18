#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include "qicf-format.h"
#include "qicf-cow.h"

static int tests_passed = 0;
static int tests_total = 0;

#define TEST(name) do { tests_total++; printf("  Test %d: %s ... ", tests_total, name); } while(0)
#define PASS() do { tests_passed++; printf("PASSED\n"); } while(0)
#define FAIL(msg) do { printf("FAILED: %s\n", msg); return 1; } while(0)

static int test_checksum(void) {
    TEST("node checksum computation");

    float data[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    uint32_t cs1 = qicf_node_checksum(data, sizeof(data));
    uint32_t cs2 = qicf_node_checksum(data, sizeof(data));
    if (cs1 != cs2) FAIL("checksum not deterministic");

    float data2[8] = {1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 6.0f, 7.0f, 8.0f};
    uint32_t cs3 = qicf_node_checksum(data2, sizeof(data2));
    if (cs1 == cs3) FAIL("different data should produce different checksum");

    uint32_t cs4 = qicf_node_checksum(NULL, 0);
    uint32_t cs5 = qicf_node_checksum(NULL, 0);
    if (cs4 != cs5) FAIL("empty checksum not deterministic");

    PASS();
    return 0;
}

static int test_snapshot_and_rollback(void) {
    TEST("snapshot and rollback");

    struct qicf_context *ctx = qicf_init_empty();
    if (!ctx) FAIL("init_empty failed");

    struct qicf_block_info block;
    memset(&block, 0, sizeof(block));
    strcpy(block.name, "test");
    strcpy(block.description, "coverage test");
    block.tag_hash = qicf_tag_with_domain(0, QICF_DOMAIN_COGNITIVE);
    uint64_t bid = qicf_add_block(ctx, &block);

    float orig_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    struct qicf_node_info ninfo;
    memset(&ninfo, 0, sizeof(ninfo));
    ninfo.coord.x = 10; ninfo.coord.y = 20; ninfo.coord.z = 30;
    ninfo.quant_type = OLM_TYPE_F32;
    ninfo.n_dims = 1;
    ninfo.dims[0] = 4;
    uint64_t nid = qicf_add_node(ctx, bid, &ninfo, orig_data, sizeof(orig_data));

    struct qicf_cow_training_context *tc = qicf_cow_init(ctx);
    if (!tc) FAIL("cow_init failed");

    if (!qicf_cow_snapshot_node(tc, nid)) FAIL("snapshot failed");
    if (qicf_cow_active_snapshot_count(tc) != 1) FAIL("snapshot count wrong");

    float new_data[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    if (!qicf_cow_write_node_data(tc, nid, new_data, sizeof(new_data)))
        FAIL("write_node_data failed");

    float *check = (float *)qicf_get_node_data(ctx, nid);
    if (!check) FAIL("get_node_data returned NULL");
    if (check[0] != 10.0f || check[3] != 40.0f) FAIL("data not updated");

    if (!qicf_cow_rollback(tc)) FAIL("rollback failed");

    float *restored = (float *)qicf_get_node_data(ctx, nid);
    if (!restored) FAIL("get_node_data after rollback returned NULL");
    if (restored[0] != 1.0f || restored[3] != 4.0f) FAIL("data not restored by rollback");

    qicf_cow_free(tc);
    qicf_free(ctx);
    PASS();
    return 0;
}

static int test_commit(void) {
    TEST("commit protocol");

    struct qicf_context *ctx = qicf_init_empty();
    if (!ctx) FAIL("init_empty failed");

    struct qicf_block_info block;
    memset(&block, 0, sizeof(block));
    strcpy(block.name, "test");
    block.tag_hash = qicf_tag_with_domain(0, QICF_DOMAIN_COGNITIVE);
    uint64_t bid = qicf_add_block(ctx, &block);

    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    struct qicf_node_info ninfo;
    memset(&ninfo, 0, sizeof(ninfo));
    ninfo.quant_type = OLM_TYPE_F32;
    ninfo.n_dims = 1;
    ninfo.dims[0] = 4;
    uint64_t nid = qicf_add_node(ctx, bid, &ninfo, data, sizeof(data));

    struct qicf_cow_training_context *tc = qicf_cow_init(ctx);

    if (!qicf_cow_snapshot_node(tc, nid)) FAIL("snapshot failed");

    float new_data[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    if (!qicf_cow_write_node_data(tc, nid, new_data, sizeof(new_data)))
        FAIL("write_node_data failed");

    struct qicf_node_info after_write = qicf_get_node(ctx, nid);
    uint32_t pre_commit_cs = after_write.checksum;
    (void)pre_commit_cs;

    if (!qicf_cow_commit(tc)) FAIL("commit failed");

    struct qicf_node_info after_commit = qicf_get_node(ctx, nid);
    uint32_t committed_cs = after_commit.checksum;
    uint32_t expected_cs = qicf_node_checksum(new_data, sizeof(new_data));
    if (committed_cs != expected_cs) FAIL("checksum mismatch after commit");

    if (!qicf_cow_verify_node(tc, nid)) FAIL("verify_node failed after commit");

    qicf_cow_free(tc);
    qicf_free(ctx);
    PASS();
    return 0;
}

static int test_auto_snapshot_on_write(void) {
    TEST("auto-snapshot on write without explicit snapshot");

    struct qicf_context *ctx = qicf_init_empty();
    if (!ctx) FAIL("init_empty failed");

    struct qicf_block_info block;
    memset(&block, 0, sizeof(block));
    strcpy(block.name, "test");
    block.tag_hash = qicf_tag_with_domain(0, QICF_DOMAIN_COGNITIVE);
    uint64_t bid = qicf_add_block(ctx, &block);

    float data[2] = {100.0f, 200.0f};
    struct qicf_node_info ninfo;
    memset(&ninfo, 0, sizeof(ninfo));
    ninfo.quant_type = OLM_TYPE_F32;
    ninfo.n_dims = 1;
    ninfo.dims[0] = 2;
    uint64_t nid = qicf_add_node(ctx, bid, &ninfo, data, sizeof(data));

    struct qicf_cow_training_context *tc = qicf_cow_init(ctx);

    float new_data[2] = {300.0f, 400.0f};
    if (!qicf_cow_write_node_data(tc, nid, new_data, sizeof(new_data)))
        FAIL("auto-snapshot write failed");

    float *check = (float *)qicf_get_node_data(ctx, nid);
    if (check[0] != 300.0f) FAIL("data not updated");

    if (!qicf_cow_rollback(tc)) FAIL("rollback after auto-snapshot failed");

    float *restored = (float *)qicf_get_node_data(ctx, nid);
    if (restored[0] != 100.0f || restored[1] != 200.0f)
        FAIL("rollback after auto-snapshot did not restore original");

    qicf_cow_free(tc);
    qicf_free(ctx);
    PASS();
    return 0;
}

static int test_verify_corruption(void) {
    TEST("verify detects corruption");

    struct qicf_context *ctx = qicf_init_empty();
    if (!ctx) FAIL("init_empty failed");

    struct qicf_block_info block;
    memset(&block, 0, sizeof(block));
    strcpy(block.name, "test");
    block.tag_hash = qicf_tag_with_domain(0, QICF_DOMAIN_COGNITIVE);
    uint64_t bid = qicf_add_block(ctx, &block);

    float data[3] = {1.0f, 2.0f, 3.0f};
    struct qicf_node_info ninfo;
    memset(&ninfo, 0, sizeof(ninfo));
    ninfo.quant_type = OLM_TYPE_F32;
    ninfo.n_dims = 1;
    ninfo.dims[0] = 3;
    uint64_t nid = qicf_add_node(ctx, bid, &ninfo, data, sizeof(data));

    struct qicf_cow_training_context *tc = qicf_cow_init(ctx);

    if (!qicf_cow_verify_node(tc, nid)) FAIL("verify should pass on clean node");

    float *corrupt = (float *)qicf_get_node_data(ctx, nid);
    if (corrupt) corrupt[0] = 999.0f;

    if (qicf_cow_verify_node(tc, nid)) FAIL("verify should detect corruption");

    qicf_cow_free(tc);
    qicf_free(ctx);
    PASS();
    return 0;
}

static int test_file_roundtrip_checksum(void) {
    TEST("file write/read preserves checksums");

    struct qicf_context *ctx = qicf_init_empty();
    if (!ctx) FAIL("init_empty failed");

    qicf_set_model_name(ctx, "cow-test");
    qicf_set_algo_flag(ctx, QICF_ALGO_BIT_COW_TRAINING);

    struct qicf_block_info block;
    memset(&block, 0, sizeof(block));
    strcpy(block.name, "weights");
    block.tag_hash = qicf_tag_with_domain(0, QICF_DOMAIN_LINGUISTIC);
    uint64_t bid = qicf_add_block(ctx, &block);

    float data[6] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    struct qicf_node_info ninfo;
    memset(&ninfo, 0, sizeof(ninfo));
    ninfo.quant_type = OLM_TYPE_F32;
    ninfo.n_dims = 1;
    ninfo.dims[0] = 6;
    uint64_t nid = qicf_add_node(ctx, bid, &ninfo, data, sizeof(data));

    uint32_t original_cs = qicf_get_node(ctx, nid).checksum;
    uint32_t expected_cs = qicf_node_checksum(data, sizeof(data));
    if (original_cs != expected_cs) FAIL("initial checksum mismatch");

    if (!qicf_write_to_file(ctx, "/tmp/test_cow_checksum.qicf"))
        FAIL("write failed");

    struct qicf_context *loaded = qicf_init_from_file("/tmp/test_cow_checksum.qicf");
    if (!loaded) FAIL("load failed");

    struct qicf_node_info loaded_node = qicf_get_node(loaded, nid);
    if (loaded_node.checksum != original_cs) FAIL("checksum not preserved on disk");

    qicf_free(loaded);
    qicf_free(ctx);
    PASS();
    return 0;
}

int main(void) {
    printf("=== CoW & Live-Training Tests ===\n");
    printf("\n--- Checksum ---\n");   test_checksum();
    printf("\n--- Copy-on-Write ---\n"); test_snapshot_and_rollback();
    test_commit();
    test_auto_snapshot_on_write();
    printf("\n--- Verification ---\n"); test_verify_corruption();
    printf("\n--- Serialization ---\n"); test_file_roundtrip_checksum();

    printf("\n=== %d/%d tests passed ===\n", tests_passed, tests_total);
    return (tests_passed == tests_total) ? 0 : 1;
}
