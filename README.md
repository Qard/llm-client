# llm_client

Minimal multi-provider LLM HTTP client for Crystal with typed tool definitions via [llm-tool](https://github.com/Qard/llm-tool), native tool/function calling, and inline `<tool_call>` XML/JSON fallback parsing (for Qwen3-Coder / Hermes / local gateways).

Supports:
- **OpenAI Chat Completions** (`/v1/chat/completions` — OpenAI, OpenRouter, Ollama, LM Studio, vLLM, Groq, etc.)
- **OpenAI Responses API** (`/v1/responses`)
- **Anthropic Messages API** (`/v1/messages`)
- **Google Gemini** (`:generateContent`)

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

### Provider Shortcuts

```crystal
# OpenAI Chat Completions (/v1/chat/completions)
openai = LlmClient::Client.openai(model: "gpt-4.1-mini", api_key: ENV["OPENAI_API_KEY"])

# OpenAI Responses API (/v1/responses)
responses = LlmClient::Client.openai_responses(model: "gpt-5.1", api_key: ENV["OPENAI_API_KEY"])

# Anthropic Messages API
anthropic = LlmClient::Client.anthropic(model: "claude-sonnet-4-5", api_key: ENV["ANTHROPIC_API_KEY"])

# Google Gemini native generateContent API
gemini = LlmClient::Client.gemini(model: "gemini-2.5-flash", api_key: ENV["GEMINI_API_KEY"])

# List available models on any provider
models = openai.list_models
models.each { |m| puts "#{m.id} (#{m.display_name || m.owned_by})" }
```
