#ifndef QICF_PLUGIN_BRIDGE_H
#define QICF_PLUGIN_BRIDGE_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Go plugin bridge (spec 05) ───────────────────────────────── */

/* These functions are implemented in Go and exported via cgo.
   The C/Rust side calls them to verify facts and distill content. */

int   StartVerifier(int minConsensus, int maxSources);
void  SetMinConsensus(int n);
void  SetMaxSources(int n);
char *VerifyFact(const char *query, const char *sourcesJSON, const char *schemaJSON);
char *DistillContent(const char *content, const char *format);
char *PrepareWriteBack(const char *distilledJSON, uint64_t targetNodeId);
int   AddFoundationNode(const char *tag, const char *dataJSON, const char *reason);
int   StartPlugin(const char *configJSON);

/* ── Callbacks: Go → C core ──────────────────────────────────── */
/* These are implemented in C and callable from Go via cgo. */

bool qicf_bridge_write_node_data(void *cow_ctx, uint64_t node_id,
                                 const void *data, size_t data_size);
bool qicf_bridge_commit(void *cow_ctx);
bool qicf_bridge_rollback(void *cow_ctx);
void *qicf_bridge_load_model(const char *path);

#ifdef __cplusplus
}
#endif

#endif
