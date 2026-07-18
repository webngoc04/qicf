package plugins

/*
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"os"
)

var globalVerifier *Verifier
var globalDistiller *Distiller

func init() {
	globalVerifier = NewVerifier(2, 5)
	globalDistiller = NewDistiller()
}

//export StartVerifier
func StartVerifier(minConsensus C.int, maxSources C.int) C.int {
	globalVerifier = NewVerifier(int(minConsensus), int(maxSources))
	if globalVerifier == nil {
		return 0
	}
	return 1
}

//export SetMinConsensus
func SetMinConsensus(n C.int) {
	if globalVerifier != nil {
		globalVerifier.SetMinConsensus(int(n))
	}
}

//export SetMaxSources
func SetMaxSources(n C.int) {
	if globalVerifier != nil {
		globalVerifier.SetMaxSources(int(n))
	}
}

//export VerifyFact
func VerifyFact(query *C.char, sourcesJSON *C.char, schemaJSON *C.char) *C.char {
	if globalVerifier == nil || query == nil {
		return nil
	}

	q := C.GoString(query)
	var sources []string
	if sourcesJSON != nil {
		if err := json.Unmarshal([]byte(C.GoString(sourcesJSON)), &sources); err != nil {
			sources = defaultSources()
		}
	} else {
		sources = defaultSources()
	}

	var schema []byte
	if schemaJSON != nil {
		schema = []byte(C.GoString(schemaJSON))
	}

	fact, passed, reason := globalVerifier.Verify(q, sources, schema)

	result := map[string]interface{}{
		"verified": passed,
		"reason":   reason,
		"fact":     fact,
	}

	data, _ := json.Marshal(result)
	return C.CString(string(data))
}

//export DistillContent
func DistillContent(content *C.char, sourceURL *C.char, schemaJSON *C.char) *C.char {
	if globalDistiller == nil || content == nil {
		return nil
	}

	c := C.GoString(content)
	src := ""
	if sourceURL != nil {
		src = C.GoString(sourceURL)
	}

	var block DistilledBlock
	if schemaJSON != nil {
		block = globalDistiller.DistillWithSchema(c, src, []byte(C.GoString(schemaJSON)))
	} else {
		block = globalDistiller.Distill(c, src)
	}

	data, _ := json.Marshal(block)
	return C.CString(string(data))
}

//export PrepareWriteBack
func PrepareWriteBack(distilledJSON *C.char, nodeID C.ulonglong) *C.char {
	if globalDistiller == nil || distilledJSON == nil {
		return nil
	}

	var block DistilledBlock
	if err := json.Unmarshal([]byte(C.GoString(distilledJSON)), &block); err != nil {
		return nil
	}

	payload, err := globalDistiller.PrepareWriteBack(block, uint64(nodeID))
	if err != nil {
		return nil
	}

	return C.CString(string(payload))
}

//export AddFoundationNode
func AddFoundationNode(id C.ulonglong, statement *C.char, category *C.char) C.int {
	if globalVerifier == nil || statement == nil || category == nil {
		return 0
	}

	globalVerifier.AddFoundationNode(FoundationNode{
		ID:        uint64(id),
		Statement: C.GoString(statement),
		Category:  C.GoString(category),
	})
	return 1
}

func defaultSources() []string {
	ddg := os.Getenv("OLLASM_DDG_URL")
	if ddg == "" {
		ddg = "https://html.duckduckgo.com/html/?q="
	}
	return []string{
		"https://en.wikipedia.org/w/index.php?search=",
		"https://www.britannica.com/search?query=",
		"https://www.khanacademy.org/search?page_search_query=",
		ddg,
	}
}

func apiSourcesFromEnv() []string {
	var sources []string
	if key := os.Getenv("OLLASM_GOOGLE_API_KEY"); key != "" {
		cx := os.Getenv("OLLASM_GOOGLE_CX")
		if cx == "" {
			cx = "017576662512468239146"
		}
		sources = append(sources, fmt.Sprintf(
			"https://www.googleapis.com/customsearch/v1?key=%s&cx=%s&q=", key, cx))
	}
	if key := os.Getenv("OLLASM_TAVILY_API_KEY"); key != "" {
		sources = append(sources, fmt.Sprintf(
			"https://api.tavily.com/search?api_key=%s&query=", key))
	}
	if key := os.Getenv("OLLASM_BRAVE_API_KEY"); key != "" {
		sources = append(sources, fmt.Sprintf(
			"https://api.search.brave.com/res/v1/web/search?q="))
	}
	return sources
}

func customSourcesFromConfig(path string) []string {
	if path == "" {
		path = os.Getenv("OLLASM_SOURCES_CONFIG")
	}
	if path == "" {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var cfg struct {
		Sources []string `json:"sources"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil
	}
	return cfg.Sources
}

func init() {
	envSources := apiSourcesFromEnv()
	customSources := customSourcesFromConfig("")
	if len(envSources) > 0 || len(customSources) > 0 {
		allSources := append(defaultSources(), envSources...)
		allSources = append(allSources, customSources...)
		if globalVerifier != nil {
			globalVerifier.SetMaxSources(len(allSources))
		}
	}
}
