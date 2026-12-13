require "./spec_helper"

describe LlmClient::Client do
  it "detects local endpoints and readiness cleanly" do
    local_cfg = LlmClient::Config.new(base_url: "http://127.0.0.1:11434/v1", model: "qwen2.5")
    local_cfg.local_endpoint?.should be_true
    local_cfg.ready?.should be_true

    remote_no_key = LlmClient::Config.new(base_url: "https://api.openai.com/v1", model: "gpt-4.1-mini", api_key: "")
    remote_no_key.local_endpoint?.should be_false
    remote_no_key.ready?.should be_false

    remote_with_key = LlmClient::Config.new(base_url: "https://api.openai.com/v1", model: "gpt-4.1-mini", api_key: "sk-test")
    remote_with_key.ready?.should be_true

    oai = LlmClient::Client.openai(api_key: "sk-test")
    oai.config.resolved_api_format.should eq(LlmClient::ApiFormat::OpenAI)
    oai.config.base_url.should eq("https://api.openai.com/v1")
  end

  it "completes /models test_connection and /chat/completions with native tool_calls" do
    server = HTTP::Server.new do |ctx|
      ctx.response.content_type = "application/json"
      case ctx.request.path
      when "/v1/models"
        ctx.response.print %({"data":[{"id":"test-model"}]})
      when "/v1/chat/completions"
        req = JSON.parse(ctx.request.body.not_nil!.gets_to_end)
        req["model"].as_s.should eq("test-model")
        ctx.response.print({
          "choices" => [
            {
              "finish_reason" => "tool_calls",
              "message"       => {
                "role"       => "assistant",
                "content"    => "",
                "tool_calls" => [
                  {
                    "id"       => "call_1",
                    "type"     => "function",
                    "function" => {"name" => "read_file", "arguments" => %({"path":"src/main.cr"})},
                  },
                ],
              },
            },
          ],
          "usage" => {"prompt_tokens" => 10, "completion_tokens" => 5},
        }.to_json)
      else
        ctx.response.status_code = 404
      end
    end

    addr = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }

    begin
      client = LlmClient::Client.new(base_url: "http://127.0.0.1:#{addr.port}/v1", model: "test-model")
      ok, msg = client.test_connection
      ok.should be_true
      msg.should contain("test-model")

      tool = LlmClient::ToolSpec.new("read_file", "Read a file", %({"type":"object","properties":{"path":{"type":"string"}}}))
      res = client.chat([LlmClient::Message.new("user", "Inspect main.cr")], tools: [tool])
      res.tool_calls.size.should eq(1)
      res.tool_calls[0].name.should eq("read_file")
      res.prompt_tokens.should eq(10)
      res.completion_tokens.should eq(5)
    ensure
      server.close
    end
  end

  it "parses both Qwen3 XML and Hermes JSON inline <tool_call> blocks and strips tags" do
    xml = %(<think>checking</think><tool_call><function=search_code><parameter=query>foo</parameter><parameter=limit>20</parameter></function></tool_call>Done.)
    calls = LlmClient::Client.parse_inline_tool_calls(xml)
    calls.size.should eq(1)
    calls[0].name.should eq("search_code")
    JSON.parse(calls[0].arguments_json)["query"].as_s.should eq("foo")
    JSON.parse(calls[0].arguments_json)["limit"].as_i.should eq(20)
    LlmClient::Client.strip_tool_call_tags(xml).should eq("Done.")

    hermes = %(<tool_call>{"name":"ping","arguments":{"host":"localhost"}}</tool_call>)
    hcalls = LlmClient::Client.parse_inline_tool_calls(hermes)
    hcalls.size.should eq(1)
    hcalls[0].name.should eq("ping")
    JSON.parse(hcalls[0].arguments_json)["host"].as_s.should eq("localhost")
  end

  it "integrates directly with typed LLM::Tool classes and LLM::ToolRegistry" do
    registry = LLM::ToolRegistry.new
    registry.register(MultiplyTool)

    received_schema : JSON::Any? = nil
    server = HTTP::Server.new do |ctx|
      ctx.response.content_type = "application/json"
      req = JSON.parse(ctx.request.body.try(&.gets_to_end) || "{}")
      received_schema = req["tools"][0]["function"]["parameters"]
      ctx.response.print({
        "choices" => [
          {
            "finish_reason" => "tool_calls",
            "message"       => {
              "role"       => "assistant",
              "content"    => "",
              "tool_calls" => [
                {
                  "id"       => "call_mul",
                  "type"     => "function",
                  "function" => {"name" => "multiply", "arguments" => %({"a":6,"b":7})},
                },
              ],
            },
          },
        ],
        "usage" => {"prompt_tokens" => 5, "completion_tokens" => 3},
      }.to_json)
    end

    addr = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }

    begin
      client = LlmClient::Client.new(base_url: "http://127.0.0.1:#{addr.port}/v1", model: "test-model")
      res = client.chat([LlmClient::Message.new("user", "What is 6 * 7?")], tools: registry)

      schema = received_schema
      schema.should_not be_nil
      if schema
        schema["properties"]["a"]["type"].as_s.should eq("integer")
        schema["required"].as_a.map(&.as_s).should eq(["a", "b"])
      end

      res.tool_calls.size.should eq(1)
      tool_msg = client.execute_tool_call(res.tool_calls.first, registry)
      tool_msg.role.should eq("tool")
      tool_msg.tool_call_id.should eq("call_mul")
      tool_msg.content.should eq("42")
    ensure
      server.close
    end
  end

  it "auto-detects Anthropic format and completes multi-turn Messages API tool calling" do
    auto_anthropic = LlmClient::Config.new(base_url: "https://api.anthropic.com/v1", model: "claude-sonnet-4-5", api_key: "sk-ant")
    auto_anthropic.resolved_api_format.should eq(LlmClient::ApiFormat::Anthropic)

    auto_openrouter = LlmClient::Config.new(base_url: "https://openrouter.ai/api/v1", model: "anthropic/claude-sonnet-4-5", api_key: "sk-or")
    auto_openrouter.resolved_api_format.should eq(LlmClient::ApiFormat::OpenAI)

    registry = LLM::ToolRegistry.new
    registry.register(MultiplyTool)

    requests = [] of JSON::Any
    seen_api_key = ""
    seen_version = ""

    server = HTTP::Server.new do |ctx|
      ctx.response.content_type = "application/json"
      case ctx.request.path
      when "/v1/messages"
        seen_api_key = ctx.request.headers["x-api-key"]? || ""
        seen_version = ctx.request.headers["anthropic-version"]? || ""
        req = JSON.parse(ctx.request.body.try(&.gets_to_end) || "{}")
        requests << req

        if requests.size == 1
          ctx.response.print({
            "id"          => "msg_1",
            "type"        => "message",
            "role"        => "assistant",
            "stop_reason" => "tool_use",
            "content"     => [
              {"type" => "text", "text" => "Calculating..."},
              {"type" => "tool_use", "id" => "toolu_1", "name" => "multiply", "input" => {"a" => 6, "b" => 7}},
            ],
            "usage" => {"input_tokens" => 25, "output_tokens" => 12},
          }.to_json)
        else
          ctx.response.print({
            "id"          => "msg_2",
            "type"        => "message",
            "role"        => "assistant",
            "stop_reason" => "end_turn",
            "content"     => [
              {"type" => "text", "text" => "6 * 7 is 42."},
            ],
            "usage" => {"input_tokens" => 40, "output_tokens" => 8},
          }.to_json)
        end
      else
        ctx.response.status_code = 404
      end
    end

    addr = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }

    begin
      client = LlmClient::Client.anthropic(
        model: "claude-sonnet-4-5",
        api_key: "sk-ant-test",
        base_url: "http://127.0.0.1:#{addr.port}/v1"
      )

      messages = [
        LlmClient::Message.new("system", "You are concise."),
        LlmClient::Message.new("user", "What is 6 * 7?"),
      ]

      turn1 = client.chat(messages, tools: registry)
      seen_api_key.should eq("sk-ant-test")
      seen_version.should eq(LlmClient::Config::DEFAULT_ANTHROPIC_VERSION)
      turn1.content.should eq("Calculating...")
      turn1.finish_reason.should eq("tool_use")
      turn1.prompt_tokens.should eq(25)
      turn1.completion_tokens.should eq(12)
      turn1.tool_calls.size.should eq(1)
      turn1.tool_calls.first.id.should eq("toolu_1")

      # Verify request 1 had top-level system and flat input_schema tools
      requests[0]["system"].as_s.should eq("You are concise.")
      requests[0]["tools"][0]["name"].as_s.should eq("multiply")
      requests[0]["tools"][0]["input_schema"]["properties"]["a"]["type"].as_s.should eq("integer")

      # Append assistant tool_calls + tool result and send turn 2
      messages << LlmClient::Message.new("assistant", turn1.content, tool_calls: turn1.tool_calls)
      messages << client.execute_tool_call(turn1.tool_calls.first, registry)

      turn2 = client.chat(messages, tools: registry)
      turn2.content.should eq("6 * 7 is 42.")
      turn2.finish_reason.should eq("end_turn")

      # Verify request 2 serialized assistant tool_use and user tool_result blocks
      req2_msgs = requests[1]["messages"].as_a
      req2_msgs[1]["role"].as_s.should eq("assistant")
      req2_msgs[1]["content"][1]["type"].as_s.should eq("tool_use")
      req2_msgs[2]["role"].as_s.should eq("user")
      req2_msgs[2]["content"][0]["type"].as_s.should eq("tool_result")
      req2_msgs[2]["content"][0]["tool_use_id"].as_s.should eq("toolu_1")
      req2_msgs[2]["content"][0]["content"].as_s.should eq("42")
    ensure
      server.close
    end
  end

  it "auto-detects Google Gemini format and completes multi-turn generateContent tool calling" do
    auto_gemini = LlmClient::Config.new(base_url: "https://generativelanguage.googleapis.com/v1beta", model: "gemini-2.5-flash", api_key: "sk-gem")
    auto_gemini.resolved_api_format.should eq(LlmClient::ApiFormat::Gemini)

    auto_gemini_openai = LlmClient::Config.new(base_url: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash", api_key: "sk-gem")
    auto_gemini_openai.resolved_api_format.should eq(LlmClient::ApiFormat::OpenAI)

    registry = LLM::ToolRegistry.new
    registry.register(MultiplyTool)

    requests = [] of JSON::Any
    seen_goog_key = ""

    server = HTTP::Server.new do |ctx|
      ctx.response.content_type = "application/json"
      case ctx.request.path
      when "/v1beta/models/gemini-2.5-flash:generateContent"
        seen_goog_key = ctx.request.headers["x-goog-api-key"]? || ""
        req = JSON.parse(ctx.request.body.try(&.gets_to_end) || "{}")
        requests << req

        if requests.size == 1
          ctx.response.print({
            "candidates" => [
              {
                "finishReason" => "STOP",
                "content"      => {
                  "role"  => "model",
                  "parts" => [
                    {"functionCall" => {"name" => "multiply", "args" => {"a" => 6, "b" => 7}}},
                  ],
                },
              },
            ],
            "usageMetadata" => {"promptTokenCount" => 18, "candidatesTokenCount" => 7},
          }.to_json)
        else
          ctx.response.print({
            "candidates" => [
              {
                "finishReason" => "STOP",
                "content"      => {
                  "role"  => "model",
                  "parts" => [{"text" => "The answer is 42."}],
                },
              },
            ],
            "usageMetadata" => {"promptTokenCount" => 30, "candidatesTokenCount" => 6},
          }.to_json)
        end
      else
        ctx.response.status_code = 404
      end
    end

    addr = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }

    begin
      client = LlmClient::Client.gemini(
        model: "gemini-2.5-flash",
        api_key: "goog-test-key",
        base_url: "http://127.0.0.1:#{addr.port}/v1beta"
      )

      messages = [
        LlmClient::Message.new("system", "Be brief."),
        LlmClient::Message.new("user", "Multiply 6 and 7."),
      ]

      turn1 = client.chat(messages, tools: registry)
      seen_goog_key.should eq("goog-test-key")
      turn1.tool_calls.size.should eq(1)
      turn1.tool_calls.first.name.should eq("multiply")
      turn1.prompt_tokens.should eq(18)
      turn1.completion_tokens.should eq(7)

      requests[0]["systemInstruction"]["parts"][0]["text"].as_s.should eq("Be brief.")
      requests[0]["tools"][0]["functionDeclarations"][0]["name"].as_s.should eq("multiply")

      messages << LlmClient::Message.new("assistant", turn1.content, tool_calls: turn1.tool_calls)
      messages << client.execute_tool_call(turn1.tool_calls.first, registry)

      turn2 = client.chat(messages, tools: registry)
      turn2.content.should eq("The answer is 42.")

      req2_contents = requests[1]["contents"].as_a
      req2_contents[1]["role"].as_s.should eq("model")
      req2_contents[1]["parts"][0]["functionCall"]["name"].as_s.should eq("multiply")
      req2_contents[2]["role"].as_s.should eq("user")
      req2_contents[2]["parts"][0]["functionResponse"]["name"].as_s.should eq("multiply")
      req2_contents[2]["parts"][0]["functionResponse"]["response"]["result"].as_s.should eq("42")
    ensure
      server.close
    end
  end

  it "supports OpenAI Responses API (/v1/responses) with multi-turn function_call items" do
    auto_resp = LlmClient::Config.new(base_url: "https://api.openai.com/v1/responses", model: "gpt-5.1", api_key: "sk-oai")
    auto_resp.resolved_api_format.should eq(LlmClient::ApiFormat::OpenAIResponses)

    registry = LLM::ToolRegistry.new
    registry.register(MultiplyTool)

    requests = [] of JSON::Any

    server = HTTP::Server.new do |ctx|
      ctx.response.content_type = "application/json"
      case ctx.request.path
      when "/v1/responses"
        req = JSON.parse(ctx.request.body.try(&.gets_to_end) || "{}")
        requests << req

        if requests.size == 1
          ctx.response.print({
            "id"     => "resp_1",
            "status" => "completed",
            "output" => [
              {
                "type"      => "function_call",
                "call_id"   => "fc_1",
                "name"      => "multiply",
                "arguments" => %({"a":6,"b":7}),
              },
            ],
            "usage" => {"input_tokens" => 15, "output_tokens" => 9},
          }.to_json)
        else
          ctx.response.print({
            "id"     => "resp_2",
            "status" => "completed",
            "output" => [
              {
                "type"    => "message",
                "role"    => "assistant",
                "content" => [{"type" => "output_text", "text" => "Result is 42."}],
              },
            ],
            "usage" => {"input_tokens" => 28, "output_tokens" => 5},
          }.to_json)
        end
      else
        ctx.response.status_code = 404
      end
    end

    addr = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }

    begin
      client = LlmClient::Client.openai_responses(
        model: "gpt-5.1",
        api_key: "sk-test",
        base_url: "http://127.0.0.1:#{addr.port}/v1"
      )

      messages = [
        LlmClient::Message.new("system", "Use tools."),
        LlmClient::Message.new("user", "6 * 7?"),
      ]

      turn1 = client.chat(messages, tools: registry)
      turn1.tool_calls.size.should eq(1)
      turn1.tool_calls.first.id.should eq("fc_1")
      turn1.prompt_tokens.should eq(15)
      turn1.completion_tokens.should eq(9)

      requests[0]["instructions"].as_s.should eq("Use tools.")
      requests[0]["tools"][0]["type"].as_s.should eq("function")
      requests[0]["tools"][0]["name"].as_s.should eq("multiply")

      messages << LlmClient::Message.new("assistant", turn1.content, tool_calls: turn1.tool_calls)
      messages << client.execute_tool_call(turn1.tool_calls.first, registry)

      turn2 = client.chat(messages, tools: registry)
      turn2.content.should eq("Result is 42.")

      req2_input = requests[1]["input"].as_a
      req2_input[1]["type"].as_s.should eq("function_call")
      req2_input[1]["call_id"].as_s.should eq("fc_1")
      req2_input[2]["type"].as_s.should eq("function_call_output")
      req2_input[2]["call_id"].as_s.should eq("fc_1")
      req2_input[2]["output"].as_s.should eq("42")
    ensure
      server.close
    end
  end

  it "lists models across OpenAI, Anthropic, and Google Gemini endpoints" do
    server = HTTP::Server.new do |ctx|
      ctx.response.content_type = "application/json"
      case ctx.request.path
      when "/openai/v1/models"
        ctx.response.print({
          "data" => [
            {"id" => "gpt-4.1-mini", "owned_by" => "openai"},
            {"id" => "gpt-5.1", "owned_by" => "openai"},
          ],
        }.to_json)
      when "/anthropic/v1/models"
        ctx.response.print({
          "data" => [
            {"id" => "claude-sonnet-4-5", "display_name" => "Claude Sonnet 4.5", "type" => "model"},
          ],
        }.to_json)
      when "/gemini/v1beta/models"
        ctx.response.print({
          "models" => [
            {
              "name"             => "models/gemini-2.5-flash",
              "displayName"      => "Gemini 2.5 Flash",
              "description"      => "Fast multimodal model",
              "inputTokenLimit"  => 1048576,
              "outputTokenLimit" => 65536,
            },
          ],
        }.to_json)
      else
        ctx.response.status_code = 404
      end
    end

    addr = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }

    begin
      oai_models = LlmClient::Client.openai(api_key: "sk-test", base_url: "http://127.0.0.1:#{addr.port}/openai/v1").list_models
      oai_models.map(&.id).should eq(["gpt-4.1-mini", "gpt-5.1"])
      oai_models.first.owned_by.should eq("openai")

      ant_models = LlmClient::Client.anthropic(api_key: "sk-ant", base_url: "http://127.0.0.1:#{addr.port}/anthropic/v1").list_models
      ant_models.size.should eq(1)
      ant_models.first.id.should eq("claude-sonnet-4-5")
      ant_models.first.display_name.should eq("Claude Sonnet 4.5")

      gem_models = LlmClient::Client.gemini(api_key: "sk-gem", base_url: "http://127.0.0.1:#{addr.port}/gemini/v1beta").list_models
      gem_models.size.should eq(1)
      gem_models.first.id.should eq("gemini-2.5-flash")
      gem_models.first.display_name.should eq("Gemini 2.5 Flash")
      gem_models.first.input_token_limit.should eq(1048576)
      gem_models.first.output_token_limit.should eq(65536)
    ensure
      server.close
    end
  end

  it "passes reasoning_effort strings cleanly across all four API formats" do
    captured = {} of String => JSON::Any

    server = HTTP::Server.new do |ctx|
      ctx.response.content_type = "application/json"
      body = JSON.parse(ctx.request.body.try(&.gets_to_end) || "{}")
      captured[ctx.request.path] = body
      case ctx.request.path
      when "/oai/chat/completions"
        ctx.response.print %({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]})
      when "/resp/responses"
        ctx.response.print %({"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]})
      when "/ant/messages"
        ctx.response.print %({"stop_reason":"end_turn","content":[{"type":"text","text":"ok"}]})
      when "/gem/models/gemini-3-flash:generateContent"
        ctx.response.print %({"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"ok"}]}}]})
      else
        ctx.response.status_code = 404
      end
    end

    addr = server.bind_tcp("127.0.0.1", 0)
    spawn { server.listen }
    msgs = [LlmClient::Message.new("user", "hi")]

    begin
      LlmClient::Client.openai(api_key: "k", base_url: "http://127.0.0.1:#{addr.port}/oai").chat(msgs, reasoning_effort: "high")
      LlmClient::Client.openai_responses(api_key: "k", base_url: "http://127.0.0.1:#{addr.port}/resp").chat(msgs, reasoning_effort: "medium")
      LlmClient::Client.anthropic(api_key: "k", base_url: "http://127.0.0.1:#{addr.port}/ant").chat(msgs, reasoning_effort: "max")
      LlmClient::Client.gemini(model: "gemini-3-flash", api_key: "k", base_url: "http://127.0.0.1:#{addr.port}/gem").chat(msgs, reasoning_effort: "low")

      captured["/oai/chat/completions"]["reasoning_effort"].as_s.should eq("high")
      captured["/resp/responses"]["reasoning"]["effort"].as_s.should eq("medium")
      captured["/ant/messages"]["output_config"]["effort"].as_s.should eq("max")
      captured["/gem/models/gemini-3-flash:generateContent"]["generationConfig"]["thinkingConfig"]["thinkingLevel"].as_s.should eq("low")
    ensure
      server.close
    end
  end
end

class MultiplyTool
  include LLM::Tool

  tool_name "multiply"
  auto_register false
  description "Multiply two integers"

  def call(a : Int64, b : Int64) : Int64
    a * b
  end
end
