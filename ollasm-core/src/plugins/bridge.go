package plugins

/*
*/
import "C"

import (
	"encoding/json"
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
	return []string{
		"https://en.wikipedia.org/w/index.php?search=",
		"https://www.britannica.com/search?query=",
		"https://www.khanacademy.org/search?page_search_query=",
	}
}
