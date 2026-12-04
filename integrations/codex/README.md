# Codex integration

Build ComputePilot and install its Python worker using the [quickstart](../../README.md#quickstart). From the checkout, generate a configuration for the current install.

```bash
computepilot setup --agent codex
```

Merge the generated `[mcp_servers.computepilot]` block into your Codex configuration. The [static template](mcp_config.toml) is available if you prefer to configure the binary path yourself. Keep the MCP server's working directory at the ComputePilot checkout so it can locate the worker and profiles.

See the [integration guide](../../docs/agent-integration.md) for skill routing and the benchmark workflow.
