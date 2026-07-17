package plugins

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unicode"
)

type DistilledBlock struct {
	OriginalSource  string            `json:"original_source"`
	Summary         string            `json:"summary"`
	KeyFacts        []string          `json:"key_facts"`
	Entities        []string          `json:"entities"`
	SemanticHash    uint32            `json:"semantic_hash"`
	TokenCount      int               `json:"token_count"`
	Metadata        map[string]string `json:"metadata,omitempty"`
}

type Distiller struct {
	maxTokens      int
	condenseRatio  float64
}

func NewDistiller() *Distiller {
	return &Distiller{
		maxTokens:     4096,
		condenseRatio: 0.3,
	}
}

func (d *Distiller) Distill(rawContent string, sourceURL string) DistilledBlock {
	cleaned := cleanContent(rawContent)
	sentences := splitSentences(cleaned)

	keyFacts := extractKeyFacts(sentences)
	entities := extractEntities(cleaned)
	summary := generateSummary(sentences, keyFacts, d.condenseRatio)
	sHash := computeSemanticHash(cleaned)

	tokenEstimate := estimateTokens(summary)

	if tokenEstimate > d.maxTokens {
		summary = truncateToTokens(summary, d.maxTokens)
		tokenEstimate = d.maxTokens
	}

	return DistilledBlock{
		OriginalSource: sourceURL,
		Summary:        summary,
		KeyFacts:       keyFacts,
		Entities:       entities,
		SemanticHash:   sHash,
		TokenCount:     tokenEstimate,
		Metadata: map[string]string{
			"source":        sourceURL,
			"original_size": fmt.Sprintf("%d", len(rawContent)),
			"distilled":     fmt.Sprintf("%d", len(summary)),
		},
	}
}

func (d *Distiller) DistillWithSchema(rawContent string, sourceURL string, schema []byte) DistilledBlock {
	block := d.Distill(rawContent, sourceURL)

	var knowledgeSchema map[string]interface{}
	if err := json.Unmarshal(schema, &knowledgeSchema); err == nil {
		if priority, ok := knowledgeSchema["priority_entities"]; ok {
			if prioList, ok := priority.([]interface{}); ok {
				for _, pe := range prioList {
					if peStr, ok := pe.(string); ok {
						if !contains(block.Entities, peStr) &&
							strings.Contains(strings.ToLower(block.Summary), strings.ToLower(peStr)) {
							block.Entities = append(block.Entities, peStr)
						}
					}
				}
			}
		}
	}

	return block
}

func (d *Distiller) PrepareWriteBack(block DistilledBlock, nodeID uint64) ([]byte, error) {
	payload := map[string]interface{}{
		"node_id":        nodeID,
		"summary":        block.Summary,
		"key_facts":      block.KeyFacts,
		"entities":       block.Entities,
		"semantic_hash":  block.SemanticHash,
		"token_count":    block.TokenCount,
		"source":         block.OriginalSource,
	}

	return json.Marshal(payload)
}

func cleanContent(raw string) string {
	var b strings.Builder
	b.Grow(len(raw))

	inTag := false
	for _, r := range raw {
		if r == '<' {
			inTag = true
			continue
		}
		if r == '>' {
			inTag = false
			continue
		}
		if !inTag && r != '\r' {
			b.WriteRune(r)
		}
	}

	result := b.String()

	result = strings.NewReplacer(
		"&amp;", "&", "&lt;", "<", "&gt;", ">",
		"&quot;", "\"", "&#39;", "'",
	).Replace(result)

	return result
}

func splitSentences(content string) []string {
	var sentences []string
	var current strings.Builder

	for _, r := range content {
		current.WriteRune(r)
		if r == '.' || r == '!' || r == '?' {
			s := strings.TrimSpace(current.String())
			if len(s) > 10 {
				sentences = append(sentences, s)
			}
			current.Reset()
		}
	}

	if current.Len() > 10 {
		sentences = append(sentences, strings.TrimSpace(current.String()))
	}

	return sentences
}

func extractKeyFacts(sentences []string) []string {
	var facts []string
	seen := make(map[string]bool)

	for _, s := range sentences {
		lower := strings.ToLower(s)

		if strings.Contains(lower, "is") ||
			strings.Contains(lower, "are") ||
			strings.Contains(lower, "was") ||
			strings.Contains(lower, "were") ||
			strings.Contains(lower, "has") ||
			strings.Contains(lower, "have") ||
			strings.Contains(lower, "found") ||
			strings.Contains(lower, "shows") ||
			strings.Contains(lower, "demonstrates") {

			key := normalizeKey(s)
			if !seen[key] {
				seen[key] = true
				facts = append(facts, s)
			}
		}
	}

	if len(facts) > 10 {
		facts = facts[:10]
	}

	return facts
}

func extractEntities(content string) []string {
	words := strings.Fields(content)
	entitySet := make(map[string]bool)

	for _, w := range words {
		cleaned := strings.Trim(w, ".,!?;:\"'()[]{}")
		if len(cleaned) < 3 {
			continue
		}

		if unicode.IsUpper(rune(cleaned[0])) {
			isStop := false
			for _, stop := range []string{"The", "This", "That", "These", "Those", "We", "It", "They", "He", "She"} {
				if cleaned == stop {
					isStop = true
					break
				}
			}
			if !isStop {
				entitySet[cleaned] = true
			}
		}
	}

	entities := make([]string, 0, len(entitySet))
	for e := range entitySet {
		entities = append(entities, e)
	}

	if len(entities) > 20 {
		entities = entities[:20]
	}

	return entities
}

func generateSummary(sentences []string, keyFacts []string, ratio float64) string {
	if len(sentences) == 0 {
		return ""
	}

	if len(keyFacts) > 0 {
		needed := int(math.Ceil(float64(len(sentences)) * ratio))
		if needed < len(keyFacts) {
			needed = len(keyFacts)
		}
		if needed > len(sentences) {
			needed = len(sentences)
		}

		selected := make(map[int]bool)
		for _, kf := range keyFacts {
			for i, s := range sentences {
				if s == kf {
					selected[i] = true
				}
			}
		}

		for i := 0; i < needed && len(selected) < needed; i++ {
			selected[i] = true
		}

		var result []string
		for i, s := range sentences {
			if selected[i] {
				result = append(result, s)
			}
		}
		return strings.Join(result, " ")
	}

	limit := int(math.Ceil(float64(len(sentences)) * ratio))
	if limit < 1 {
		limit = 1
	}

	selected := sentences[:limit]
	return strings.Join(selected, " ")
}

func computeSemanticHash(content string) uint32 {
	var h uint32 = 0xDEADBEEF
	for _, b := range []byte(content) {
		h ^= uint32(b)
		h *= 0x85EBCA6B
		h ^= h >> 16
	}
	return h
}

func estimateTokens(text string) int {
	return len(strings.Fields(text)) + len(text)/4
}

func truncateToTokens(text string, maxTokens int) string {
	words := strings.Fields(text)
	if len(words) <= maxTokens {
		return text
	}
	return strings.Join(words[:maxTokens], " ")
}

func normalizeKey(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == ' ' {
			b.WriteRune(r)
		}
	}
	return strings.TrimSpace(b.String())
}

func contains(slice []string, s string) bool {
	for _, item := range slice {
		if item == s {
			return true
		}
	}
	return false
}
