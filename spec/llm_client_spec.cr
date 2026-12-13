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
