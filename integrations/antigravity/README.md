# Antigravity integration

Build ComputePilot and install its Python worker using the [quickstart](../../README.md#quickstart). From the checkout, generate a configuration for the current install.

```bash
computepilot setup --agent antigravity
```

Merge the generated `mcpServers.computepilot` entry into your Antigravity MCP configuration. To configure the executable path yourself, start with the [static template](mcp_config.json). Launch the MCP server from the ComputePilot checkout so it can locate the worker and profiles.

See the [integration guide](../../docs/agent-integration.md) for skill routing and the benchmark workflow.
