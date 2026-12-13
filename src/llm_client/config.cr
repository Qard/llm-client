require "json"
require "./version"

module LlmClient
  # Connection & request configuration for an OpenAI-compatible Chat Completions endpoint.
  struct Config
    include JSON::Serializable

    property base_url : String = "https://api.openai.com/v1"
    property model : String = "gpt-4.1-mini"
    property api_key : String = ""
    property timeout_seconds : Int32 = 90
    property user_agent : String = "llm_client.cr/#{LlmClient::VERSION}"

    def initialize(
      @base_url : String = "https://api.openai.com/v1",
      @model : String = "gpt-4.1-mini",
      @api_key : String = "",
      @timeout_seconds : Int32 = 90,
      @user_agent : String = "llm_client.cr/#{LlmClient::VERSION}",
    )
    end

    # Local OpenAI-compatible servers (Ollama, LM Studio, vLLM) do not require an API key.
    def local_endpoint? : Bool
      url = @base_url.downcase
      url.includes?("localhost") || url.includes?("127.0.0.1") || url.includes?("::1")
    end

    def ready? : Bool
      !@base_url.strip.empty? && !@model.strip.empty? && (local_endpoint? || !@api_key.strip.empty?)
    end
  end
end
