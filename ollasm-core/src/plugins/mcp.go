package plugins

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"sync"
)

type Tool struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	InputSchema any    `json:"inputSchema"`
}

type Resource struct {
	URI         string `json:"uri"`
	Name        string `json:"name"`
	Description string `json:"description"`
	MimeType    string `json:"mimeType"`
}

type MCPServer struct {
	mu         sync.RWMutex
	name       string
	version    string
	tools      map[string]Tool
	resources  map[string]Resource
	httpServer *http.Server
}

func NewMCPServer(name, version string) *MCPServer {
	return &MCPServer{
		name:      name,
		version:   version,
		tools:     make(map[string]Tool),
		resources: make(map[string]Resource),
	}
}

func (s *MCPServer) RegisterTool(t Tool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.tools[t.Name] = t
}

func (s *MCPServer) RegisterResource(r Resource) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.resources[r.URI] = r
}

type JSONRPCRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type JSONRPCResponse struct {
	JSONRPC string `json:"jsonrpc"`
	ID      any    `json:"id"`
	Result  any    `json:"result,omitempty"`
	Error   *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

func (s *MCPServer) handleRPC(w http.ResponseWriter, r *http.Request) {
	var req JSONRPCRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	var resp JSONRPCResponse
	resp.JSONRPC = "2.0"
	resp.ID = req.ID

	switch req.Method {
	case "initialize":
		resp.Result = map[string]any{
			"protocolVersion": "0.1.0",
			"capabilities": map[string]any{
				"tools":     true,
				"resources": true,
			},
			"serverInfo": map[string]string{
				"name":    s.name,
				"version": s.version,
			},
		}
	case "tools/list":
		s.mu.RLock()
		tools := make([]Tool, 0, len(s.tools))
		for _, t := range s.tools {
			tools = append(tools, t)
		}
		s.mu.RUnlock()
		resp.Result = map[string]any{"tools": tools}
	case "resources/list":
		s.mu.RLock()
		resources := make([]Resource, 0, len(s.resources))
		for _, r := range s.resources {
			resources = append(resources, r)
		}
		s.mu.RUnlock()
		resp.Result = map[string]any{"resources": resources}
	default:
		resp.Error = &struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
		}{
			Code:    -32601,
			Message: fmt.Sprintf("Method not found: %s", req.Method),
		}
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (s *MCPServer) Start(addr string) error {
	mux := http.NewServeMux()
	mux.HandleFunc("/mcp", s.handleRPC)
	s.httpServer = &http.Server{Addr: addr, Handler: mux}
	log.Printf("MCP server %s v%s starting on %s", s.name, s.version, addr)
	return s.httpServer.ListenAndServe()
}

func (s *MCPServer) Stop() error {
	if s.httpServer != nil {
		return s.httpServer.Close()
	}
	return nil
}
