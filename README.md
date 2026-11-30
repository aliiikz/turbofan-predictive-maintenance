# Turbofan Predictive Maintenance

Predicting when aircraft jet engines will fail, using NASA's C-MAPSS sensor data, plus a small Go MCP server so an AI assistant can ask which engines need maintenance.

I have always been interested in aviation, so I picked a predictive maintenance problem on jet engines.

```
NASA sensor data ──► train.py (Python) ──► results/predictions.json ──► mcp-server (Go) ◄── AI assistant
                     • RUL model                (health of each engine)       2 tools
                     • degradation check
```

## How it works

`train.py` is one script that:

1. Loads 100 engines that each run until they fail (`train_FD001.txt`).
2. Adds the target, **RUL** (remaining useful life): last cycle minus current cycle, capped at 125 because nothing changes early in an engine's life.
3. Drops the 7 sensors that never change and adds a rolling mean (last 10 cycles) to smooth the noise.
4. Trains a **Random Forest** to predict RUL. Validation holds out 20% of the engines, split **by engine**, so the model is never tested on an engine it has already seen.
5. Detects **degradation**: each engine is compared with its own first 20 cycles. When the sensors move more than 3 standard deviations away on average, the engine is degrading.
6. Gives every test engine a status: `critical` (under 30 cycles left), `warning` (under 60 or degrading) or `healthy`.

## Results

| | RMSE (cycles, lower is better) |
|---|---|
| Baseline, always predict the average | 41.7 |
| Random Forest, validation engines | 16.9 |
| Random Forest, **official NASA test set** | **19.8** |

The degradation check found all 100 training engines before they failed, with a median warning of 31 cycles, and never fired in the first 70% of an engine's life.

![RUL predictions](results/rul_predictions.png)

![Sensor trend](results/sensor_trend.png)

## MCP server (Go)

[MCP](https://modelcontextprotocol.io) lets AI assistants call tools. `mcp-server/main.go` reads `results/predictions.json` and offers two read-only tools:

| Tool | Returns |
|---|---|
| `list_engines` | Engines sorted by fewest cycles left, optionally only `critical`, `warning` or `healthy` |
| `get_engine` | Predicted RUL, degradation and status of one engine |

The assistant never sees `true_rul`. In real life nobody knows it, so it only gets the predictions.

I use it with [Antigravity CLI](https://antigravity.google), which reads MCP servers from `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "turbofan": {
      "command": "/home/you/turbofan-predictive-maintenance/mcp-server/mcp-server",
      "args": ["-predictions", "/home/you/turbofan-predictive-maintenance/results/predictions.json"]
    }
  }
}
```

Then ask "Which engines should we service first, and why?"

![Antigravity CLI using the MCP tools](doc/agy.png)

## Run it

1. Download `CMAPSSData.zip` from the [NASA data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) and put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in a `data/` folder.

2. Python:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pytest -q
   python train.py
   ```

3. Go:

   ```bash
   cd mcp-server
   go mod tidy
   go test ./...
   go build
   ```

GitHub Actions runs the Python and Go tests on every push.

## Next steps

- Compare with a deep learning model (LSTM).
- Run the model on live, streaming sensor data.
- Try the harder subsets FD002 to FD004 (several operating conditions).

## Dataset

A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008. NASA Ames Prognostics Center of Excellence.
