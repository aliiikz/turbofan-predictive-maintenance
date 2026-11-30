// MCP server that lets an AI assistant ask about the engine predictions
// made by train.py.
//
// It reads results/predictions.json. One engine in that file looks like:
//
//	{"engine_id": 81, "last_cycle": 213, "predicted_rul": 9.1, "true_rul": 8,
//	 "degrading": true, "degradation_start_cycle": 190, "status": "critical"}
//
// The AI app (for example Antigravity CLI) starts this program and talks to
// it over stdin/stdout. Usage:
//
//	mcp-server -predictions /path/to/results/predictions.json
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"sort"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// Engine is one engine from predictions.json. true_rul is left out on
// purpose: in real life nobody knows it, so the AI only sees predictions.
type Engine struct {
	ID                    int     `json:"engine_id"`
	LastCycle             int     `json:"last_cycle"`
	PredictedRUL          float64 `json:"predicted_rul"`
	Degrading             bool    `json:"degrading"`
	DegradationStartCycle *int    `json:"degradation_start_cycle"`
	Status                string  `json:"status"`
}

func loadEngines(path string) ([]Engine, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var file struct {
		Engines []Engine `json:"engines"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, err
	}
	return file.Engines, nil
}

// filterAndSort returns the engines with the given status (all if empty),
// with the fewest predicted cycles left first.
func filterAndSort(engines []Engine, status string) []Engine {
	var out []Engine
	for _, e := range engines {
		if status == "" || e.Status == status {
			out = append(out, e)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].PredictedRUL < out[j].PredictedRUL })
	return out
}

func findEngine(engines []Engine, id int) (Engine, error) {
	for _, e := range engines {
		if e.ID == id {
			return e, nil
		}
	}
	return Engine{}, fmt.Errorf("engine %d not found", id)
}

// Tool inputs and outputs. The SDK reads the json and jsonschema tags to
// tell the AI which arguments each tool takes.
type ListInput struct {
	Status string `json:"status,omitempty" jsonschema:"optional filter: critical, warning or healthy"`
}

type ListOutput struct {
	Engines []Engine `json:"engines"`
}

type GetInput struct {
	EngineID int `json:"engine_id" jsonschema:"engine number, from 1 to 100"`
}

func newServer(engines []Engine) *mcp.Server {
	server := mcp.NewServer(&mcp.Implementation{Name: "turbofan", Version: "1.0.0"}, nil)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "list_engines",
		Description: "List engines sorted by fewest predicted cycles left, optionally only one status.",
	}, func(ctx context.Context, req *mcp.CallToolRequest, in ListInput) (*mcp.CallToolResult, ListOutput, error) {
		return nil, ListOutput{Engines: filterAndSort(engines, in.Status)}, nil
	})

	mcp.AddTool(server, &mcp.Tool{
		Name:        "get_engine",
		Description: "Get the predicted remaining life and degradation status of one engine.",
	}, func(ctx context.Context, req *mcp.CallToolRequest, in GetInput) (*mcp.CallToolResult, Engine, error) {
		engine, err := findEngine(engines, in.EngineID)
		return nil, engine, err
	})

	return server
}

func main() {
	path := flag.String("predictions", "../results/predictions.json", "path to predictions.json")
	flag.Parse()

	engines, err := loadEngines(*path)
	if err != nil {
		log.Fatal(err)
	}
	// stdout is used by MCP itself, so logs go to stderr (the log default)
	log.Printf("loaded %d engines", len(engines))

	if err := newServer(engines).Run(context.Background(), &mcp.StdioTransport{}); err != nil {
		log.Fatal(err)
	}
}
