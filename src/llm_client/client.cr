require "http/client"
require "json"
require "uri"
require "./version"
require "./config"
require "./types"

module LlmClient
  # Minimal, zero-dependency OpenAI-compatible Chat Completions client with
  # native function/tool calling support. Works with OpenAI, OpenRouter,
  # Ollama (`/v1`), LM Studio, vLLM, and any other OpenAI-compatible gateway.
  class Client
    getter config : Config

    def initialize(@config : Config)
    end

    def initialize(
      base_url : String,
      model : String,
      api_key : String = "",
      timeout_seconds : Int32 = 90,
      user_agent : String = "llm_client.cr/#{LlmClient::VERSION}",
      api_format : ApiFormat = ApiFormat::Auto,
      anthropic_version : String = Config::DEFAULT_ANTHROPIC_VERSION,
      reasoning_effort : String? = nil,
    )
      @config = Config.new(
        base_url: base_url,
        model: model,
        api_key: api_key,
        timeout_seconds: timeout_seconds,
        user_agent: user_agent,
        api_format: api_format,
        anthropic_version: anthropic_version,
        reasoning_effort: reasoning_effort
      )
    end

    # Returns standard reasoning level dropdown choices for `format`.
    def self.reasoning_levels(format : ApiFormat) : Array(String)
      case format
      when .anthropic?
        ["none", "low", "medium", "high", "max"]
      when .gemini?
        ["none", "minimal", "low", "medium", "high"]
      else
        ["none", "minimal", "low", "medium", "high", "xhigh"]
      end
    end

    # Returns standard reasoning level dropdown choices for this client's resolved API format.
    def reasoning_levels : Array(String)
      Client.reasoning_levels(@config.resolved_api_format)
    end

    # Convenience constructor for OpenAI Chat Completions (`/v1/chat/completions`).
    def self.openai(
      model : String = "gpt-4.1-mini",
      api_key : String = ENV["OPENAI_API_KEY"]? || "",
      base_url : String = "https://api.openai.com/v1",
      timeout_seconds : Int32 = 90,
    ) : self
      new(
        base_url: base_url,
        model: model,
        api_key: api_key,
        timeout_seconds: timeout_seconds,
        api_format: ApiFormat::OpenAI
      )
    end

    # Convenience constructor for Anthropic's Messages API.
    def self.anthropic(
      model : String = "claude-sonnet-4-5",
      api_key : String = ENV["ANTHROPIC_API_KEY"]? || "",
      base_url : String = "https://api.anthropic.com/v1",
      timeout_seconds : Int32 = 90,
      anthropic_version : String = Config::DEFAULT_ANTHROPIC_VERSION,
    ) : self
      new(
        base_url: base_url,
        model: model,
        api_key: api_key,
        timeout_seconds: timeout_seconds,
        api_format: ApiFormat::Anthropic,
        anthropic_version: anthropic_version
      )
    end

    # Convenience constructor for Google Gemini's native `generateContent` API.
    def self.gemini(
      model : String = "gemini-2.5-flash",
      api_key : String = ENV["GEMINI_API_KEY"]? || "",
      base_url : String = "https://generativelanguage.googleapis.com/v1beta",
      timeout_seconds : Int32 = 90,
    ) : self
      new(
        base_url: base_url,
        model: model,
        api_key: api_key,
        timeout_seconds: timeout_seconds,
        api_format: ApiFormat::Gemini
      )
    end

    # Convenience constructor for OpenAI's Responses API (`/v1/responses`).
    def self.openai_responses(
      model : String = "gpt-5.1",
      api_key : String = ENV["OPENAI_API_KEY"]? || "",
      base_url : String = "https://api.openai.com/v1",
      timeout_seconds : Int32 = 90,
    ) : self
      new(
        base_url: base_url,
        model: model,
        api_key: api_key,
        timeout_seconds: timeout_seconds,
        api_format: ApiFormat::OpenAIResponses
      )
    end

    # Lists available models from the provider's `/models` endpoint
    # (works across OpenAI, OpenAI Responses, Anthropic, and Google Gemini).
    def list_models : Array(ModelInfo)
      raise Error.new("Base URL is required.") if @config.base_url.strip.empty?
      raise Error.new("API key required for non-local endpoint.") unless @config.local_endpoint? || !@config.api_key.strip.empty?

      uri = URI.parse(models_endpoint_url)
      client = build_http_client(uri)

      begin
        res = client.get(uri.request_target, headers: auth_headers)
        unless res.status_code >= 200 && res.status_code < 300
          detail = extract_error_message(res.body)
          raise Error.new("LLM HTTP #{res.status_code}: #{detail}")
        end
        parse_models_response(res.body)
      rescue ex : Error
        raise ex
      rescue ex
        raise Error.new("Failed to list models: #{ex.message}")
      ensure
        client.close
      end
    end

    # Quick connectivity check against `{base_url}/models` (falls back to a tiny
    # completion ping if `/models` isn't implemented by a custom proxy).
    def test_connection : Tuple(Bool, String)
      return {false, "Base URL and Model are required."} if @config.base_url.strip.empty? || @config.model.strip.empty?
      return {false, "API key required for non-local endpoint."} unless @config.ready?

      url = endpoint_url("/models")
      uri = URI.parse(url)
      client = build_http_client(uri)
      begin
        res = client.get(uri.request_target, headers: auth_headers)
        if res.status_code >= 200 && res.status_code < 300
          return {true, "Connected to #{@config.base_url} (model: #{@config.model})"}
        elsif res.status_code == 401 || res.status_code == 403
          return {false, "Authentication failed (HTTP #{res.status_code}). Check your API key."}
        end
      rescue ex
        return {false, "Connection error: #{ex.message}"}
      ensure
        client.close
      end

      # Fallback tiny chat completion check
      begin
        resp = chat([Message.new("user", "Reply with OK.")], max_tokens: 8)
        {true, "Connected (#{@config.model}): #{resp.content.strip}"}
      rescue ex
        {false, ex.message || "Connection failed"}
      end
    end

    # Sends a `/chat/completions` request using tools from an `LLM::ToolRegistry`.
    def chat(
      messages : Array(Message),
      tools : LLM::ToolRegistry,
      temperature : Float64 = 0.2,
      max_tokens : Int32 = 1600,
      reasoning_effort : String? = @config.reasoning_effort,
    ) : CompletionResult
      specs = tools.tools.map { |tool| ToolSpec.from_tool(tool) }
      chat(messages, tools: specs, temperature: temperature, max_tokens: max_tokens, reasoning_effort: reasoning_effort)
    end

    # Sends a `/chat/completions` request using an array of `LLM::Tool` instances.
    def chat(
      messages : Array(Message),
      tools : Array(LLM::Tool),
      temperature : Float64 = 0.2,
      max_tokens : Int32 = 1600,
      reasoning_effort : String? = @config.reasoning_effort,
    ) : CompletionResult
      specs = tools.map { |tool| ToolSpec.from_tool(tool) }
      chat(messages, tools: specs, temperature: temperature, max_tokens: max_tokens, reasoning_effort: reasoning_effort)
    end

    # Executes a `ToolCall` against `registry` and wraps the result as a `role: "tool"` `Message`.
    def execute_tool_call(call : ToolCall, registry : LLM::ToolRegistry) : Message
      result = registry.invoke(call.name, call.arguments_json)
      Message.new("tool", result.content, tool_call_id: call.id, tool_name: call.name)
    end

    # Sends a chat request (OpenAI `/chat/completions`, OpenAI `/responses`,
    # Anthropic `/messages`, or Google Gemini `:generateContent`) with optional tool definitions.
    def chat(
      messages : Array(Message),
      tools : Array(ToolSpec) = [] of ToolSpec,
      temperature : Float64 = 0.2,
      max_tokens : Int32 = 1600,
      reasoning_effort : String? = @config.reasoning_effort,
    ) : CompletionResult
      raise Error.new("LLM provider not configured (check Base URL, Model, and API Key).") unless @config.ready?

      effort = normalized_effort(reasoning_effort)
      format = @config.resolved_api_format
      body, url = case format
                  when .anthropic?
                    {build_anthropic_request_body(messages, tools, temperature, max_tokens, effort), endpoint_url("/messages")}
                  when .gemini?
                    {build_gemini_request_body(messages, tools, temperature, max_tokens, effort), gemini_endpoint_url}
                  when .open_ai_responses?
                    {build_responses_request_body(messages, tools, temperature, max_tokens, effort), endpoint_url("/responses")}
                  else
                    {build_request_body(messages, tools, temperature, max_tokens, effort), endpoint_url("/chat/completions")}
                  end

      uri = URI.parse(url)
      client = build_http_client(uri)

      begin
        headers = auth_headers
        headers["Content-Type"] = "application/json"
        res = client.post(uri.request_target, headers: headers, body: body)
        unless res.status_code >= 200 && res.status_code < 300
          detail = extract_error_message(res.body)
          raise Error.new("LLM HTTP #{res.status_code}: #{detail}")
        end

        case format
        when .anthropic?
          parse_anthropic_completion(res.body)
        when .gemini?
          parse_gemini_completion(res.body)
        when .open_ai_responses?
          parse_responses_completion(res.body)
        else
          parse_completion(res.body, parse_inline_tools: !tools.empty?)
        end
      rescue ex : Error
        raise ex
      rescue ex
        raise Error.new("LLM request failed: #{ex.message}")
      ensure
        client.close
      end
    end

    # Parses both Qwen3-Coder XML `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
    # and Hermes/Qwen2.5 `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks.
    def self.parse_inline_tool_calls(text : String) : Array(ToolCall)
      calls = [] of ToolCall
      idx = 0
      text.scan(/<tool_call>\s*(.*?)\s*<\/tool_call>/m) do |match|
        inner = match[1].strip
        idx += 1
        call_id = "inline_call_#{idx}"

        # Format A: Qwen3-Coder XML <function=NAME> <parameter=KEY>VAL</parameter> </function>
        if fn_m = inner.match(/<function=([a-zA-Z0-9_\-]+)>(.*?)<\/function>/m)
          fn_name = fn_m[1].strip
          fn_body = fn_m[2]
          args_json = JSON.build do |j|
            j.object do
              fn_body.scan(/<parameter=([a-zA-Z0-9_\-]+)>(.*?)<\/parameter>/m) do |pm|
                k = pm[1].strip
                v = pm[2].strip
                if iv = v.to_i64?
                  j.field k, iv
                elsif v == "true"
                  j.field k, true
                elsif v == "false"
                  j.field k, false
                else
                  j.field k, v
                end
              end
            end
          end
          calls << ToolCall.new(call_id, fn_name, args_json)
          next
        end

        # Format B: JSON object {"name": "...", "arguments": {...}}
        begin
          obj = JSON.parse(inner)
          if fn_name = obj["name"]?.try(&.as_s?)
            args_node = obj["arguments"]?
            args_str = if s = args_node.try(&.as_s?)
                         s
                       elsif args_node
                         args_node.to_json
                       else
                         "{}"
                       end
            calls << ToolCall.new(call_id, fn_name, args_str) unless fn_name.empty?
          end
        rescue
        end
      end
      calls
    end

    def self.strip_tool_call_tags(text : String) : String
      text
        .gsub(/<tool_call>.*?<\/tool_call>/m, "")
        .gsub(/<think>.*?<\/think>/m, "")
        .strip
    end

    private def models_endpoint_url : String
      base = @config.base_url.strip.rstrip('/')
      %w(/chat/completions /responses /messages).each do |suffix|
        if base.ends_with?(suffix)
          base = base[0, base.size - suffix.size]
          break
        end
      end
      base.ends_with?("/models") ? base : "#{base}/models"
    end

    private def parse_models_response(raw_body : String) : Array(ModelInfo)
      parsed = JSON.parse(raw_body)
      models = [] of ModelInfo

      if data = parsed["data"]?.try(&.as_a?)
        data.each do |entry|
          id = entry["id"]?.try(&.as_s?) || ""
          next if id.empty?
          models << ModelInfo.new(
            id: id,
            display_name: entry["display_name"]?.try(&.as_s?),
            owned_by: entry["owned_by"]?.try(&.as_s?),
            description: entry["description"]?.try(&.as_s?)
          )
        end
      elsif list = parsed["models"]?.try(&.as_a?)
        list.each do |entry|
          raw_name = entry["name"]?.try(&.as_s?) || entry["id"]?.try(&.as_s?) || ""
          id = raw_name.lchop("models/")
          next if id.empty?
          models << ModelInfo.new(
            id: id,
            display_name: entry["displayName"]?.try(&.as_s?),
            description: entry["description"]?.try(&.as_s?),
            input_token_limit: entry["inputTokenLimit"]?.try(&.as_i?),
            output_token_limit: entry["outputTokenLimit"]?.try(&.as_i?)
          )
        end
      end

      models
    rescue ex : JSON::ParseException
      raise Error.new("Invalid JSON from models endpoint: #{ex.message}")
    end

    private def endpoint_url(suffix : String) : String
      base = @config.base_url.strip.rstrip('/')
      if base.ends_with?(suffix)
        base
      else
        "#{base}#{suffix}"
      end
    end

    private def build_http_client(uri : URI) : HTTP::Client
      client = HTTP::Client.new(uri)
      timeout = @config.timeout_seconds.clamp(5, 180).seconds
      client.connect_timeout = 10.seconds
      client.read_timeout = timeout
      client.write_timeout = 15.seconds
      client
    end

    private def gemini_endpoint_url : String
      base = @config.base_url.strip.rstrip('/')
      return base if base.downcase.ends_with?(":generatecontent")
      "#{base}/models/#{@config.model.strip}:generateContent"
    end

    private def auth_headers : HTTP::Headers
      h = HTTP::Headers.new
      key = @config.api_key.strip
      case @config.resolved_api_format
      when .anthropic?
        h["x-api-key"] = key unless key.empty?
        ver = @config.anthropic_version.strip
        h["anthropic-version"] = ver.empty? ? Config::DEFAULT_ANTHROPIC_VERSION : ver
      when .gemini?
        h["x-goog-api-key"] = key unless key.empty?
      else
        h["Authorization"] = "Bearer #{key}" unless key.empty?
      end
      ua = @config.user_agent.strip
      h["User-Agent"] = ua unless ua.empty?
      h
    end

    private def normalized_effort(effort : String?) : String?
      return nil unless effort
      val = effort.strip.downcase
      val.empty? ? nil : val
    end

    private def build_request_body(
      messages : Array(Message),
      tools : Array(ToolSpec),
      temperature : Float64,
      max_tokens : Int32,
      reasoning_effort : String? = nil,
    ) : String
      JSON.build do |json|
        json.object do
          json.field "model", @config.model.strip
          json.field "temperature", temperature
          json.field "max_tokens", max_tokens
          if effort = reasoning_effort
            json.field "reasoning_effort", effort
          end
          json.field "messages" do
            json.array do
              messages.each do |msg|
                json.object do
                  json.field "role", msg.role
                  if c = msg.content
                    json.field "content", c
                  elsif msg.tool_calls.empty?
                    json.field "content", ""
                  else
                    json.field "content", nil
                  end
                  if tcid = msg.tool_call_id
                    json.field "tool_call_id", tcid
                  end
                  unless msg.tool_calls.empty?
                    json.field "tool_calls" do
                      json.array do
                        msg.tool_calls.each do |tc|
                          json.object do
                            json.field "id", tc.id
                            json.field "type", "function"
                            json.field "function" do
                              json.object do
                                json.field "name", tc.name
                                json.field "arguments", tc.arguments_json
                              end
                            end
                          end
                        end
                      end
                    end
                  end
                end
              end
            end
          end

          unless tools.empty?
            json.field "tools" do
              json.array do
                tools.each do |t|
                  json.object do
                    json.field "type", "function"
                    json.field "function" do
                      json.object do
                        json.field "name", t.name
                        json.field "description", t.description
                        json.field "parameters" do
                          json.raw t.parameters_json
                        end
                      end
                    end
                  end
                end
              end
            end
            json.field "tool_choice", "auto"
          end
        end
      end
    end

    private def parse_completion(raw_body : String, *, parse_inline_tools : Bool = false) : CompletionResult
      parsed = JSON.parse(raw_body)
      choice = parsed["choices"]?.try(&.as_a?.try(&.first?))
      raise Error.new("LLM returned no choices.") unless choice

      msg = choice["message"]?
      raise Error.new("LLM choice missing message.") unless msg

      content = msg["content"]?.try(&.as_s?) || ""
      finish = choice["finish_reason"]?.try(&.as_s?) || "stop"

      calls = [] of ToolCall
      if tc_arr = msg["tool_calls"]?.try(&.as_a?)
        tc_arr.each_with_index do |tc, idx|
          id = tc["id"]?.try(&.as_s?) || "call_#{idx}"
          fn = tc["function"]?
          next unless fn
          name = fn["name"]?.try(&.as_s?) || ""
          next if name.empty?
          args = if a_str = fn["arguments"]?.try(&.as_s?)
                   a_str
                 elsif a_obj = fn["arguments"]?
                   a_obj.to_json
                 else
                   "{}"
                 end
          calls << ToolCall.new(id, name, args)
        end
      end

      # Fallback: parse inline Qwen3-Coder XML or Hermes JSON `<tool_call>` blocks
      # when an OpenAI-compatible server emits them in `message.content`.
      if calls.empty? && parse_inline_tools && content.includes?("<tool_call>")
        calls = Client.parse_inline_tool_calls(content)
        content = Client.strip_tool_call_tags(content) unless calls.empty?
      end

      usage = parsed["usage"]?
      p_tok = usage.try(&.["prompt_tokens"]?.try(&.as_i?)) || 0
      c_tok = usage.try(&.["completion_tokens"]?.try(&.as_i?)) || 0

      CompletionResult.new(content, calls, finish, p_tok, c_tok)
    rescue ex : JSON::ParseException
      raise Error.new("Invalid JSON from LLM provider: #{ex.message}")
    end

    private def build_anthropic_request_body(
      messages : Array(Message),
      tools : Array(ToolSpec),
      temperature : Float64,
      max_tokens : Int32,
      reasoning_effort : String? = nil,
    ) : String
      system_parts = [] of String
      non_system = [] of Message
      messages.each do |msg|
        if msg.role == "system"
          if c = msg.content
            system_parts << c unless c.empty?
          end
        else
          non_system << msg
        end
      end

      JSON.build do |json|
        json.object do
          json.field "model", @config.model.strip
          json.field "max_tokens", max_tokens
          json.field "temperature", temperature
          if effort = reasoning_effort
            if effort == "none" || effort == "off" || effort == "disabled"
              json.field "thinking" do
                json.object { json.field "type", "disabled" }
              end
            else
              json.field "output_config" do
                json.object { json.field "effort", effort }
              end
            end
          end
          unless system_parts.empty?
            json.field "system", system_parts.join("\n\n")
          end

          json.field "messages" do
            json.array do
              idx = 0
              while idx < non_system.size
                msg = non_system[idx]
                if msg.role == "tool"
                  # Group consecutive tool results into a single user message per Anthropic's API.
                  json.object do
                    json.field "role", "user"
                    json.field "content" do
                      json.array do
                        while idx < non_system.size && non_system[idx].role == "tool"
                          tmsg = non_system[idx]
                          json.object do
                            json.field "type", "tool_result"
                            json.field "tool_use_id", tmsg.tool_call_id || ""
                            json.field "content", tmsg.content || ""
                          end
                          idx += 1
                        end
                      end
                    end
                  end
                  next
                end

                write_anthropic_message(json, msg)
                idx += 1
              end
            end
          end

          unless tools.empty?
            json.field "tools" do
              json.array do
                tools.each do |t|
                  json.object do
                    json.field "name", t.name
                    json.field "description", t.description
                    json.field "input_schema" do
                      json.raw t.parameters_json
                    end
                  end
                end
              end
            end
            json.field "tool_choice" do
              json.object { json.field "type", "auto" }
            end
          end
        end
      end
    end

    private def write_anthropic_message(json : JSON::Builder, msg : Message) : Nil
      json.object do
        json.field "role", msg.role
        if msg.role == "assistant" && !msg.tool_calls.empty?
          json.field "content" do
            json.array do
              if c = msg.content
                unless c.empty?
                  json.object do
                    json.field "type", "text"
                    json.field "text", c
                  end
                end
              end
              msg.tool_calls.each do |tc|
                json.object do
                  json.field "type", "tool_use"
                  json.field "id", tc.id
                  json.field "name", tc.name
                  json.field "input" do
                    raw_args = tc.arguments_json.strip
                    json.raw(raw_args.empty? ? "{}" : raw_args)
                  end
                end
              end
            end
          end
        else
          json.field "content", msg.content || ""
        end
      end
    end

    private def parse_anthropic_completion(raw_body : String) : CompletionResult
      parsed = JSON.parse(raw_body)
      blocks = parsed["content"]?.try(&.as_a?)
      raise Error.new("Anthropic response missing content array.") unless blocks

      text_parts = [] of String
      calls = [] of ToolCall

      blocks.each_with_index do |block, idx|
        block_type = block["type"]?.try(&.as_s?)
        case block_type
        when "text"
          if txt = block["text"]?.try(&.as_s?)
            text_parts << txt
          end
        when "tool_use"
          id = block["id"]?.try(&.as_s?) || "toolu_#{idx}"
          name = block["name"]?.try(&.as_s?) || ""
          next if name.empty?
          input = block["input"]?
          args_json = input ? input.to_json : "{}"
          calls << ToolCall.new(id, name, args_json)
        end
      end

      stop_reason = parsed["stop_reason"]?.try(&.as_s?) || "end_turn"
      usage = parsed["usage"]?
      in_tok = usage.try(&.["input_tokens"]?.try(&.as_i?)) || 0
      out_tok = usage.try(&.["output_tokens"]?.try(&.as_i?)) || 0

      CompletionResult.new(text_parts.join, calls, stop_reason, in_tok, out_tok)
    rescue ex : JSON::ParseException
      raise Error.new("Invalid JSON from Anthropic provider: #{ex.message}")
    end

    private def build_gemini_request_body(
      messages : Array(Message),
      tools : Array(ToolSpec),
      temperature : Float64,
      max_tokens : Int32,
      reasoning_effort : String? = nil,
    ) : String
      system_parts = [] of String
      non_system = [] of Message
      tool_names_by_id = {} of String => String

      messages.each do |msg|
        if msg.role == "system"
          if c = msg.content
            system_parts << c unless c.empty?
          end
        else
          msg.tool_calls.each { |tc| tool_names_by_id[tc.id] = tc.name }
          non_system << msg
        end
      end

      JSON.build do |json|
        json.object do
          unless system_parts.empty?
            json.field "systemInstruction" do
              json.object do
                json.field "parts" do
                  json.array do
                    json.object { json.field "text", system_parts.join("\n\n") }
                  end
                end
              end
            end
          end

          json.field "contents" do
            json.array do
              idx = 0
              while idx < non_system.size
                msg = non_system[idx]
                if msg.role == "tool"
                  json.object do
                    json.field "role", "user"
                    json.field "parts" do
                      json.array do
                        while idx < non_system.size && non_system[idx].role == "tool"
                          tmsg = non_system[idx]
                          fn_name = tmsg.tool_name || (tmsg.tool_call_id ? tool_names_by_id[tmsg.tool_call_id]? : nil) || "tool"
                          write_gemini_function_response(json, fn_name, tmsg.content || "")
                          idx += 1
                        end
                      end
                    end
                  end
                  next
                end

                write_gemini_message(json, msg)
                idx += 1
              end
            end
          end

          json.field "generationConfig" do
            json.object do
              json.field "temperature", temperature
              json.field "maxOutputTokens", max_tokens
              if effort = reasoning_effort
                json.field "thinkingConfig" do
                  json.object do
                    if effort == "none" || effort == "off" || effort == "disabled"
                      json.field "thinkingBudget", 0
                    else
                      json.field "thinkingLevel", effort
                    end
                  end
                end
              end
            end
          end

          unless tools.empty?
            json.field "tools" do
              json.array do
                json.object do
                  json.field "functionDeclarations" do
                    json.array do
                      tools.each do |t|
                        json.object do
                          json.field "name", t.name
                          json.field "description", t.description
                          json.field "parameters" do
                            json.raw t.parameters_json
                          end
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    private def write_gemini_message(json : JSON::Builder, msg : Message) : Nil
      role = msg.role == "assistant" ? "model" : "user"
      json.object do
        json.field "role", role
        json.field "parts" do
          json.array do
            if c = msg.content
              unless c.empty?
                json.object { json.field "text", c }
              end
            end
            msg.tool_calls.each do |tc|
              json.object do
                json.field "functionCall" do
                  json.object do
                    json.field "name", tc.name
                    json.field "args" do
                      raw_args = tc.arguments_json.strip
                      json.raw(raw_args.empty? ? "{}" : raw_args)
                    end
                  end
                end
              end
            end
          end
        end
      end
    end

    private def write_gemini_function_response(json : JSON::Builder, fn_name : String, content : String) : Nil
      json.object do
        json.field "functionResponse" do
          json.object do
            json.field "name", fn_name
            json.field "response" do
              parsed_obj = begin
                node = JSON.parse(content)
                node.as_h? ? node : nil
              rescue
                nil
              end
              if parsed_obj
                parsed_obj.to_json(json)
              else
                json.object { json.field "result", content }
              end
            end
          end
        end
      end
    end

    private def parse_gemini_completion(raw_body : String) : CompletionResult
      parsed = JSON.parse(raw_body)
      candidate = parsed["candidates"]?.try(&.as_a?.try(&.first?))
      raise Error.new("Gemini returned no candidates.") unless candidate

      parts = candidate["content"]?.try(&.["parts"]?.try(&.as_a?)) || [] of JSON::Any
      text_parts = [] of String
      calls = [] of ToolCall

      parts.each_with_index do |part, idx|
        if txt = part["text"]?.try(&.as_s?)
          text_parts << txt
        elsif fc = part["functionCall"]?
          name = fc["name"]?.try(&.as_s?) || ""
          next if name.empty?
          args = fc["args"]?
          args_json = args ? args.to_json : "{}"
          call_id = fc["id"]?.try(&.as_s?) || "gemini_call_#{idx + 1}"
          calls << ToolCall.new(call_id, name, args_json)
        end
      end

      finish = candidate["finishReason"]?.try(&.as_s?) || "STOP"
      usage = parsed["usageMetadata"]?
      in_tok = usage.try(&.["promptTokenCount"]?.try(&.as_i?)) || 0
      out_tok = usage.try(&.["candidatesTokenCount"]?.try(&.as_i?)) || 0

      CompletionResult.new(text_parts.join, calls, finish, in_tok, out_tok)
    rescue ex : JSON::ParseException
      raise Error.new("Invalid JSON from Gemini provider: #{ex.message}")
    end

    private def build_responses_request_body(
      messages : Array(Message),
      tools : Array(ToolSpec),
      temperature : Float64,
      max_tokens : Int32,
      reasoning_effort : String? = nil,
    ) : String
      system_parts = [] of String
      non_system = [] of Message

      messages.each do |msg|
        if msg.role == "system"
          if c = msg.content
            system_parts << c unless c.empty?
          end
        else
          non_system << msg
        end
      end

      JSON.build do |json|
        json.object do
          json.field "model", @config.model.strip
          json.field "temperature", temperature
          json.field "max_output_tokens", max_tokens
          if effort = reasoning_effort
            json.field "reasoning" do
              json.object { json.field "effort", effort }
            end
          end
          unless system_parts.empty?
            json.field "instructions", system_parts.join("\n\n")
          end

          json.field "input" do
            json.array do
              non_system.each do |msg|
                case msg.role
                when "tool"
                  json.object do
                    json.field "type", "function_call_output"
                    json.field "call_id", msg.tool_call_id || ""
                    json.field "output", msg.content || ""
                  end
                when "assistant"
                  if c = msg.content
                    unless c.empty?
                      json.object do
                        json.field "role", "assistant"
                        json.field "content", c
                      end
                    end
                  end
                  msg.tool_calls.each do |tc|
                    json.object do
                      json.field "type", "function_call"
                      json.field "call_id", tc.id
                      json.field "name", tc.name
                      json.field "arguments", tc.arguments_json
                    end
                  end
                else
                  json.object do
                    json.field "role", msg.role
                    json.field "content", msg.content || ""
                  end
                end
              end
            end
          end

          unless tools.empty?
            json.field "tools" do
              json.array do
                tools.each do |t|
                  json.object do
                    json.field "type", "function"
                    json.field "name", t.name
                    json.field "description", t.description
                    json.field "parameters" do
                      json.raw t.parameters_json
                    end
                  end
                end
              end
            end
            json.field "tool_choice", "auto"
          end
        end
      end
    end

    private def parse_responses_completion(raw_body : String) : CompletionResult
      parsed = JSON.parse(raw_body)
      output = parsed["output"]?.try(&.as_a?)
      raise Error.new("OpenAI Responses API payload missing output array.") unless output

      text_parts = [] of String
      calls = [] of ToolCall

      output.each_with_index do |item, idx|
        item_type = item["type"]?.try(&.as_s?)
        case item_type
        when "message"
          if content_arr = item["content"]?.try(&.as_a?)
            content_arr.each do |part|
              part_type = part["type"]?.try(&.as_s?)
              if (part_type == "output_text" || part_type == "text") && (txt = part["text"]?.try(&.as_s?))
                text_parts << txt
              end
            end
          end
        when "function_call"
          name = item["name"]?.try(&.as_s?) || ""
          next if name.empty?
          call_id = item["call_id"]?.try(&.as_s?) || item["id"]?.try(&.as_s?) || "call_#{idx + 1}"
          args = if a_str = item["arguments"]?.try(&.as_s?)
                   a_str
                 elsif a_obj = item["arguments"]?
                   a_obj.to_json
                 else
                   "{}"
                 end
          calls << ToolCall.new(call_id, name, args)
        end
      end

      content = if text_parts.empty?
                  parsed["output_text"]?.try(&.as_s?) || ""
                else
                  text_parts.join
                end
      status = parsed["status"]?.try(&.as_s?) || "completed"
      usage = parsed["usage"]?
      in_tok = usage.try(&.["input_tokens"]?.try(&.as_i?)) || 0
      out_tok = usage.try(&.["output_tokens"]?.try(&.as_i?)) || 0

      CompletionResult.new(content, calls, status, in_tok, out_tok)
    rescue ex : JSON::ParseException
      raise Error.new("Invalid JSON from OpenAI Responses API: #{ex.message}")
    end

    private def extract_error_message(body : String) : String
      parsed = JSON.parse(body)
      if msg = parsed["error"]?.try(&.["message"]?.try(&.as_s?))
        return msg
      end
      if msg = parsed["message"]?.try(&.as_s?)
        return msg
      end
      body.size > 240 ? "#{body[0, 240]}…" : body
    rescue
      body.size > 240 ? "#{body[0, 240]}…" : body
    end
  end
end
