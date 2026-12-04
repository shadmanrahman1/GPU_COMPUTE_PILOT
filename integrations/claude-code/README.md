# Claude Code integration

Build ComputePilot and install its Python worker using the [quickstart](../../README.md#quickstart). From the checkout, generate a configuration for the current install.

```bash
computepilot setup --agent claude-code
```

Merge the generated `mcpServers.computepilot` entry into the checkout's `.mcp.json`. To configure the executable path yourself, start with the [static template](mcp_config.json).

See the [integration guide](../../docs/agent-integration.md) for skill routing and the benchmark workflow.
