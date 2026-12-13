# llm_client

Minimal OpenAI-compatible Chat Completions HTTP client for Crystal with typed tool definitions via [llm-tool](https://github.com/Qard/llm-tool), native tool/function calling, and inline `<tool_call>` XML/JSON fallback parsing (for Qwen3-Coder / Hermes / local gateways).

Works with OpenAI, OpenRouter, Ollama (`/v1`), LM Studio, vLLM, and any other OpenAI-compatible endpoint.

## Usage

```crystal
require "llm_client"

class AddTool
  include LLM::Tool

  tool_name "add"
  description "Add two integers"

  def call(a : Int64, b : Int64) : Int64
    a + b
  end
end

client = LlmClient::Client.new(
  base_url: "http://localhost:11434/v1",
  model: "qwen2.5-coder:14b"
)

registry = LLM::ToolRegistry.default
messages = [
  LlmClient::Message.new("system", "You are concise."),
  LlmClient::Message.new("user", "What is 20 + 22?"),
]

res = client.chat(messages, tools: registry)
res.tool_calls.each do |call|
  messages << client.execute_tool_call(call, registry)
end
```
