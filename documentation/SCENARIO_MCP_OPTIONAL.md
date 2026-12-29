# Optional Scenario MCP integration

Scenario is an optional external MCP provider. RED AI does not require it, and
Hunyuan3D-2.1 remains the primary geometry-generation engine.

## Configuration

Set the environment variable only when a Scenario MCP endpoint is reachable
from the same runtime as RED AI:

```bash
RED_AI_SCENARIO_MCP_URL=http://127.0.0.1:9876/mcp
```

For Kaggle, loopback refers to the Kaggle runtime itself. A Scenario server on a
separate Windows computer is not reachable through Kaggle's `127.0.0.1`.
Do not expose the Blender command bridge publicly to make Scenario reachable.

## Client

Use `integrations.ScenarioMCPClient` to initialize the MCP session, discover
available tools, and call only tools advertised by that server. The client checks
required arguments from each discovered input schema and surfaces MCP errors.

The optional full toolset can be requested with `list_tools(full=True)`.
Tool names and schemas are deliberately not hard-coded: different Scenario
versions or plugin configurations may expose different capabilities.

## Current integration boundary

This connector is intentionally not wired as an automatic Hunyuan fallback.
Before routing geometry generation through Scenario, verify the actual server
tool schema, supported input types, output representation, generated file
location, and file accessibility from the RED AI runtime. Hunyuan generation
and Blender processing must continue to work when Scenario is absent.
