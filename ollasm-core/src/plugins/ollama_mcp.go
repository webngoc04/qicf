package plugins

import "C"

// OllamaMCPPlugin extends MCPServer with model-specific tools
type OllamaMCPPlugin struct {
	*MCPServer
	modelPath string
}

func NewOllamaMCPPlugin(modelPath, addr string) *OllamaMCPPlugin {
	p := &OllamaMCPPlugin{
		MCPServer: NewMCPServer("ollasm-mcp", "0.1.0"),
		modelPath: modelPath,
	}
	p.registerTools()
	return p
}

func (p *OllamaMCPPlugin) registerTools() {
	p.RegisterTool(Tool{
		Name:        "verify_fact",
		Description: "Verify a factual claim by multi-source consensus, foundation node checks, and logical consistency",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query":   map[string]any{"type": "string", "description": "the factual claim to verify"},
				"sources": map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "optional source URLs (default: Wikipedia, Britannica, Khan Academy)"},
			},
			"required": []string{"query"},
		},
	})
	p.RegisterTool(Tool{
		Name:        "distill",
		Description: "Distill raw content into a condensed semantic block with key facts and entities",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"content":    map[string]any{"type": "string", "description": "raw text content to distill"},
				"source_url": map[string]any{"type": "string", "description": "optional source URL for provenance"},
			},
			"required": []string{"content"},
		},
	})
	p.RegisterTool(Tool{
		Name:        "infer",
		Description: "Run inference on the loaded model",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"prompt": map[string]any{"type": "string"},
				"tokens": map[string]any{"type": "integer", "default": 128},
			},
		},
	})
	p.RegisterTool(Tool{
		Name:        "quantize",
		Description: "Quantize model weights",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"type": map[string]any{"type": "string", "enum": []string{"q4_0", "q4_1", "q8_0", "q4_K", "q5_K"}},
			},
		},
	})
	p.RegisterResource(Resource{
		URI:         "ollasm://model/info",
		Name:        "Model Info",
		Description: "Metadata about the loaded model",
		MimeType:    "application/json",
	})
	p.RegisterResource(Resource{
		URI:         "ollasm://verifier/nodes",
		Name:        "Foundation Nodes",
		Description: "Current foundation nodes loaded in the verifier",
		MimeType:    "application/json",
	})
	p.RegisterResource(Resource{
		URI:         "ollasm://distiller/schema",
		Name:        "Distillation Schema",
		Description: "Current distillation schema used for write-back",
		MimeType:    "application/json",
	})
}

//export StartPlugin
func StartPlugin(modelPath *C.char, addr *C.char) int {
	globalVerifier = NewVerifier(2, 5)
	globalDistiller = NewDistiller()

	p := NewOllamaMCPPlugin(C.GoString(modelPath), C.GoString(addr))
	if err := p.Start(C.GoString(addr)); err != nil {
		return 1
	}
	return 0
}
