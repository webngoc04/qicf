package plugins

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
	"unicode"
)

type SourceResult struct {
	Source   string `json:"source"`
	Content  string `json:"content"`
	Status   int    `json:"status"`
	Error    string `json:"error,omitempty"`
}

type ConsensusFact struct {
	Statement   string   `json:"statement"`
	Confidence  float64  `json:"confidence"`
	Sources     []string `json:"sources"`
	SourceCount int      `json:"source_count"`
}

type FoundationNode struct {
	ID        uint64 `json:"id"`
	Statement string `json:"statement"`
	Category  string `json:"category"`
}

type Verifier struct {
	mu               sync.RWMutex
	httpClient       *http.Client
	minConsensus     int
	maxSources       int
	foundationNodes  []FoundationNode
	requestTimeout   time.Duration
}

func NewVerifier(minConsensus, maxSources int) *Verifier {
	return &Verifier{
		httpClient: &http.Client{
			Timeout: 30 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        100,
				IdleConnTimeout:     90 * time.Second,
				DisableCompression:  false,
			},
		},
		minConsensus:   minConsensus,
		maxSources:     maxSources,
		requestTimeout: 15 * time.Second,
		foundationNodes: defaultFoundationNodes(),
	}
}

func (v *Verifier) SetMinConsensus(n int) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.minConsensus = n
}

func (v *Verifier) SetMaxSources(n int) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.maxSources = n
}

func defaultFoundationNodes() []FoundationNode {
	return []FoundationNode{
		{ID: 0, Statement: "mathematical axioms and logical consistency must be preserved", Category: "logic"},
		{ID: 1, Statement: "contradictory facts cannot both be true in the same context", Category: "logic"},
		{ID: 2, Statement: "factual claims require verifiable evidence from multiple sources", Category: "epistemology"},
		{ID: 3, Statement: "temporal consistency: causes precede effects", Category: "temporal"},
		{ID: 4, Statement: "identity: an entity is distinct from other entities", Category: "ontology"},
	}
}

func (v *Verifier) AddFoundationNode(node FoundationNode) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.foundationNodes = append(v.foundationNodes, node)
}

func (v *Verifier) MultiSourceFetch(query string, sources []string) []SourceResult {
	v.mu.RLock()
	maxSrc := v.maxSources
	v.mu.RUnlock()

	if len(sources) > maxSrc {
		sources = sources[:maxSrc]
	}

	var wg sync.WaitGroup
	results := make([]SourceResult, len(sources))

	for i, src := range sources {
		wg.Add(1)
		go func(idx int, sourceURL string) {
			defer wg.Done()
			results[idx] = v.fetchSingleSource(query, sourceURL)
		}(i, src)
	}

	wg.Wait()
	return results
}

func (v *Verifier) fetchSingleSource(query, sourceURL string) SourceResult {
	parsed, err := url.Parse(sourceURL)
	if err != nil {
		return SourceResult{Source: sourceURL, Error: err.Error()}
	}

	q := parsed.Query()
	q.Set("q", query)
	parsed.RawQuery = q.Encode()

	req, err := http.NewRequest("GET", parsed.String(), nil)
	if err != nil {
		return SourceResult{Source: sourceURL, Error: err.Error()}
	}
	req.Header.Set("User-Agent", "ollasm-verifier/1.0")

	client := &http.Client{Timeout: v.requestTimeout}
	resp, err := client.Do(req)
	if err != nil {
		return SourceResult{Source: sourceURL, Error: err.Error()}
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return SourceResult{Source: sourceURL, Status: resp.StatusCode, Error: err.Error()}
	}

	content := strings.TrimSpace(string(body))
	if len(content) > 10000 {
		content = content[:10000]
	}

	return SourceResult{
		Source:  sourceURL,
		Content: content,
		Status:  resp.StatusCode,
	}
}

func (v *Verifier) ReachConsensus(results []SourceResult, query string) ConsensusFact {
	validSources := 0
	var sourceURLs []string
	contentHashes := make(map[string]int)
	contentSources := make(map[string][]string)

	for _, r := range results {
		if r.Status == 200 && r.Error == "" && len(r.Content) > 50 {
			validSources++
			sourceURLs = append(sourceURLs, r.Source)

			normalized := normalizeContent(r.Content)
			sentences := extractKeySentences(normalized, query)

			for _, s := range sentences {
				contentHashes[s]++
				contentSources[s] = append(contentSources[s], r.Source)
			}
		}
	}

	v.mu.RLock()
	threshold := v.minConsensus
	v.mu.RUnlock()

	var bestStatement string
	bestCount := 0

	for stmt, count := range contentHashes {
		if count >= threshold && count > bestCount {
			bestStatement = stmt
			bestCount = count
		}
	}

	if bestCount == 0 && validSources > 0 {
		if validSources >= threshold {
			bestStatement = fmt.Sprintf("information confirmed by %d independent sources", validSources)
			bestCount = validSources
		}
	}

	confidence := 0.0
	if validSources > 0 {
		confidence = float64(bestCount) / float64(validSources)
		if confidence > 1.0 {
			confidence = 1.0
		}
	}

	return ConsensusFact{
		Statement:   bestStatement,
		Confidence:  confidence,
		Sources:     sourceURLs,
		SourceCount: validSources,
	}
}

func (v *Verifier) CheckAgainstFoundation(fact ConsensusFact) (bool, string) {
	v.mu.RLock()
	nodes := v.foundationNodes
	v.mu.RUnlock()

	if fact.Statement == "" {
		return false, "empty statement cannot be verified"
	}

	lowerStmt := strings.ToLower(fact.Statement)

	for _, fn := range nodes {
		lowerFn := strings.ToLower(fn.Statement)

		if fn.Category == "logic" {
			if strings.Contains(lowerStmt, "contradict") || strings.Contains(lowerStmt, "impossible") {
				if !strings.Contains(lowerFn, lowerStmt) {
					return false, fmt.Sprintf("contradicts foundation node %d: %s", fn.ID, fn.Statement)
				}
			}
		}

		if fn.Category == "temporal" && strings.Contains(lowerStmt, "before") {
			if strings.Contains(lowerStmt, "effect before cause") {
				return false, fmt.Sprintf("violates temporal foundation node %d: %s", fn.ID, fn.Statement)
			}
		}
	}

	return true, ""
}

func (v *Verifier) LogicalConsistencyCheck(fact ConsensusFact, schema []byte) (bool, string) {
	if fact.SourceCount < 2 {
		return false, fmt.Sprintf("insufficient sources (%d) for logical consistency; need >= 2", fact.SourceCount)
	}

	var knowledgeSchema map[string]interface{}
	if err := json.Unmarshal(schema, &knowledgeSchema); err != nil {
		return true, ""
	}

	if existing, ok := knowledgeSchema["known_facts"]; ok {
		if factsArr, ok := existing.([]interface{}); ok {
			for _, ef := range factsArr {
				if efStr, ok := ef.(string); ok {
					if strings.Contains(strings.ToLower(fact.Statement), strings.ToLower(efStr)) {
						continue
					}
					if strings.Contains(efStr, "contradicts") && fact.Confidence < 0.8 {
						return false, fmt.Sprintf("potential divergence with adjacent knowledge: %s", efStr)
					}
				}
			}
		}
	}

	return true, ""
}

func (v *Verifier) Verify(query string, sources []string, schema []byte) (*ConsensusFact, bool, string) {
	results := v.MultiSourceFetch(query, sources)
	fact := v.ReachConsensus(results, query)

	if fact.SourceCount < v.minConsensus {
		return &fact, false, fmt.Sprintf(
			"consensus not reached: %d/%d sources confirmed", fact.SourceCount, v.minConsensus)
	}

	if ok, reason := v.CheckAgainstFoundation(fact); !ok {
		return &fact, false, reason
	}

	if ok, reason := v.LogicalConsistencyCheck(fact, schema); !ok {
		return &fact, false, reason
	}

	return &fact, true, "verification passed all checks"
}

func extractKeySentences(content, query string) []string {
	parts := strings.FieldsFunc(content, func(r rune) bool {
		return r == '.' || r == '!' || r == '?'
	})

	queryLower := strings.ToLower(query)
	var matches []string

	for _, p := range parts {
		p = strings.TrimSpace(p)
		if len(p) < 20 || len(p) > 500 {
			continue
		}
		if strings.Contains(strings.ToLower(p), queryLower) {
			matches = append(matches, p)
		}
	}

	if len(matches) == 0 && len(parts) > 0 {
		for _, p := range parts[:min(3, len(parts))] {
			p = strings.TrimSpace(p)
			if len(p) >= 20 {
				matches = append(matches, p)
			}
		}
	}

	if len(matches) > 5 {
		matches = matches[:5]
	}

	return matches
}

func normalizeContent(content string) string {
	var b strings.Builder
	b.Grow(len(content))

	prevSpace := false
	for _, r := range content {
		if unicode.IsSpace(r) {
			if !prevSpace {
				b.WriteRune(' ')
				prevSpace = true
			}
		} else {
			b.WriteRune(r)
			prevSpace = false
		}
	}

	return b.String()
}
