# QICF Spec Part 16: Go Verifier External Search API Integration

This document specifies the integration architecture of professional external search APIs (Tavily, Brave, Google Custom Search) within the Go-based logical verifier subsystem of the **ollasm** runtime.

---

## 1. External Search Client Architecture

To perform rigorous fact-checking and consensus verification against Immutable Foundation Nodes, the Go plugin layer must connect to reliable, real-time search providers rather than generic web pages.

### A. Core Search Interfaces
The system implements a unified interface in Go:
```go
type SearchProvider interface {
    Search(ctx context.Context, query string) ([]SearchResult, error)
}

type SearchResult struct {
    Title   string `json:"title"`
    URL     string `json:"url"`
    Snippet string `json:"snippet"`
}
```

---

## 2. API Integration Designs

The verifier supports three major enterprise search APIs configurable via environment variables:

### A. Tavily Search API (Recommended)
Tavily is search-optimized for RAG and AI agent applications, returning clean, parsed textual snippets.
*   **Endpoint**: `https://api.tavily.com/search`
*   **Authentication**: Passed via `TAVILY_API_KEY` header or JSON field.
*   **JSON Request Payload**:
    ```json
    {
      "api_key": "tvly-xxx",
      "query": "Who is the president of...",
      "search_depth": "advanced",
      "max_results": 5
    }
    ```

### B. Brave Search API
Brave Search offers keyless search privacy with an structured JSON REST interface.
*   **Endpoint**: `https://api.search.brave.com/res/v1/web/search`
*   **Authentication**: Header `X-Subscription-Token: <BRAVE_SEARCH_API_KEY>`

### C. Google Custom Search Engine (CSE)
Exposes the traditional Google search index for custom engines.
*   **Endpoint**: `https://customsearch.googleapis.com/customsearch/v1`
*   **Authentication**: Query params `key=<GOOGLE_API_KEY>&cx=<GOOGLE_CX_ID>`

---

## 3. Text Parsing & Distillation Pipeline

Raw search results must be cleaned, filtered, and compressed before being processed by the verifier's ontology checking engine:

```mermaid
graph TD
    A[Raw API Payload] --> B[HTML & Markdown Stripper]
    B --> C[Keyword Frequency Filter]
    C --> D[Consensus Sentence Aggregator]
    D --> E[OntologyDB Fact Verifier]
```

1.  **HTML/Markdown Stripper**: Removes scripts, styles, tag markers, and excess whitespace to keep text under context limits.
2.  **Keyword Matching Filter**: Filters snippets that do not contain synonyms of the query concepts to prevent noise.
3.  **Consensus Aggregator**: Extracts sentences containing matching claims and passes them to [verifier.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/verifier.go#L153)'s consensus checking module.

---

## 4. Environment Variables Configuration

The Go verifier reads configuration during startup:
*   `OLLASM_SEARCH_PROVIDER`: Set to `tavily`, `brave`, or `google`.
*   `TAVILY_API_KEY`: API key for Tavily.
*   `BRAVE_SEARCH_API_KEY`: Subscription token for Brave Search.
*   `GOOGLE_API_KEY` & `GOOGLE_CX`: Google search credentials.
*   `OLLASM_MIN_CONSENSUS`: Overrides $N$ source consensus threshold (default is `3`).
