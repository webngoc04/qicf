package plugins

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

type SearchResult struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Snippet string `json:"snippet"`
}

type SearchProvider interface {
	Search(ctx context.Context, query string) ([]SearchResult, error)
}

type TavilyClient struct {
	apiKey     string
	httpClient *http.Client
}

func NewTavilyClient() *TavilyClient {
	return &TavilyClient{
		apiKey: os.Getenv("TAVILY_API_KEY"),
		httpClient: &http.Client{Timeout: 15 * time.Second},
	}
}

func (c *TavilyClient) Search(ctx context.Context, query string) ([]SearchResult, error) {
	payload := map[string]interface{}{
		"api_key":       c.apiKey,
		"query":         query,
		"search_depth":  "advanced",
		"max_results":   5,
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, "POST", "https://api.tavily.com/search", strings.NewReader(string(body)))
	if err != nil { return nil, err }
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil { return nil, err }
	defer resp.Body.Close()

	var result struct {
		Results []struct {
			Title   string `json:"title"`
			URL     string `json:"url"`
			Content string `json:"content"`
		} `json:"results"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	var out []SearchResult
	for _, r := range result.Results {
		out = append(out, SearchResult{Title: r.Title, URL: r.URL, Snippet: r.Content})
	}
	return out, nil
}

type BraveClient struct {
	apiKey     string
	httpClient *http.Client
}

func NewBraveClient() *BraveClient {
	return &BraveClient{
		apiKey: os.Getenv("BRAVE_SEARCH_API_KEY"),
		httpClient: &http.Client{Timeout: 15 * time.Second},
	}
}

func (c *BraveClient) Search(ctx context.Context, query string) ([]SearchResult, error) {
	u := fmt.Sprintf("https://api.search.brave.com/res/v1/web/search?q=%s", url.QueryEscape(query))
	req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
	if err != nil { return nil, err }
	req.Header.Set("X-Subscription-Token", c.apiKey)
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil { return nil, err }
	defer resp.Body.Close()

	var result struct {
		Web struct {
			Results []struct {
				Title       string `json:"title"`
				URL         string `json:"url"`
				Description string `json:"description"`
			} `json:"results"`
		} `json:"web"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	var out []SearchResult
	for _, r := range result.Web.Results {
		out = append(out, SearchResult{Title: r.Title, URL: r.URL, Snippet: r.Description})
	}
	return out, nil
}

type GoogleCSEClient struct {
	apiKey     string
	cx         string
	httpClient *http.Client
}

func NewGoogleCSEClient() *GoogleCSEClient {
	return &GoogleCSEClient{
		apiKey: os.Getenv("GOOGLE_API_KEY"),
		cx:     os.Getenv("GOOGLE_CX"),
		httpClient: &http.Client{Timeout: 15 * time.Second},
	}
}

func (c *GoogleCSEClient) Search(ctx context.Context, query string) ([]SearchResult, error) {
	u := fmt.Sprintf("https://customsearch.googleapis.com/customsearch/v1?key=%s&cx=%s&q=%s",
		c.apiKey, c.cx, url.QueryEscape(query))
	req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
	if err != nil { return nil, err }

	resp, err := c.httpClient.Do(req)
	if err != nil { return nil, err }
	defer resp.Body.Close()

	var result struct {
		Items []struct {
			Title   string `json:"title"`
			Link    string `json:"link"`
			Snippet string `json:"snippet"`
		} `json:"items"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	var out []SearchResult
	for _, item := range result.Items {
		out = append(out, SearchResult{Title: item.Title, URL: item.Link, Snippet: item.Snippet})
	}
	return out, nil
}

func NewSearchProvider() SearchProvider {
	switch os.Getenv("OLLASM_SEARCH_PROVIDER") {
	case "tavily":
		return NewTavilyClient()
	case "brave":
		return NewBraveClient()
	case "google":
		return NewGoogleCSEClient()
	default:
		return NewTavilyClient()
	}
}

// Text parsing & distillation pipeline

type Distiller struct{}

func NewDistiller() *Distiller { return &Distiller{} }

func (d *Distiller) StripHTML(raw string) string {
	var out strings.Builder
	inTag := false
	for _, r := range raw {
		if r == '<' { inTag = true; continue }
		if r == '>' { inTag = false; continue }
		if !inTag { out.WriteRune(r) }
	}
	return out.String()
}

func (d *Distiller) FilterByKeywords(snippets []SearchResult, keywords []string) []SearchResult {
	if len(keywords) == 0 { return snippets }
	var out []SearchResult
	for _, s := range snippets {
		lower := strings.ToLower(s.Snippet)
		for _, kw := range keywords {
			if strings.Contains(lower, strings.ToLower(kw)) {
				out = append(out, s)
				break
			}
		}
	}
	return out
}

func (d *Distiller) ExtractSentences(text string) []string {
	var sentences []string
	var buf strings.Builder
	for _, r := range text {
		buf.WriteRune(r)
		if r == '.' || r == '!' || r == '?' {
			s := strings.TrimSpace(buf.String())
			if len(s) > 10 { sentences = append(sentences, s) }
			buf.Reset()
		}
	}
	if buf.Len() > 0 {
		s := strings.TrimSpace(buf.String())
		if len(s) > 10 { sentences = append(sentences, s) }
	}
	return sentences
}

func (d *Distiller) AggregateConsensus(results []SearchResult) []string {
	seen := make(map[string]int)
	for _, r := range results {
		snippet := d.StripHTML(r.Snippet)
		sentences := d.ExtractSentences(snippet)
		for _, s := range sentences {
			seen[s]++
		}
	}
	var consensus []string
	minCount := 2
	for s, count := range seen {
		if count >= minCount {
			consensus = append(consensus, s)
		}
	}
	return consensus
}

func ReadConfigFromEnv() (provider string, minConsensus int) {
	provider = os.Getenv("OLLASM_SEARCH_PROVIDER")
	if provider == "" { provider = "tavily" }
	_, err := fmt.Sscanf(os.Getenv("OLLASM_MIN_CONSENSUS"), "%d", &minConsensus)
	if err != nil || minConsensus < 1 { minConsensus = 3 }
	return
}

type SearchResultWrapper struct {
	src SearchResult
	err error
}

func SearchAllProviders(ctx context.Context, query string, providers []SearchProvider) []SearchResultWrapper {
	results := make([]SearchResultWrapper, 0, len(providers))
	for _, p := range providers {
		res, err := p.Search(ctx, query)
		if err != nil {
			results = append(results, SearchResultWrapper{err: err})
		} else {
			for _, r := range res {
				results = append(results, SearchResultWrapper{src: r})
			}
		}
	}
	return results
}

var _ = io.Discard // ensure io import usage
