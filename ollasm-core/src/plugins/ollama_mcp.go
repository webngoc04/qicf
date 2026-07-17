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
}

//export StartPlugin
func StartPlugin(modelPath *C.char, addr *C.char) int {
	p := NewOllamaMCPPlugin(C.GoString(modelPath), C.GoString(addr))
	if err := p.Start(C.GoString(addr)); err != nil {
		return 1
	}
	return 0
}
