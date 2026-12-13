require "json"
require "./version"

module LlmClient
  # Wire protocol format for the target LLM endpoint.
  enum ApiFormat
    # Automatically selects `Anthropic` when `base_url` points to `anthropic.com`
    # or ends with `/messages`; otherwise uses `OpenAI`.
    Auto

    # OpenAI-compatible `/chat/completions` format (OpenAI, OpenRouter, Ollama, LM Studio, vLLM, etc.).
    OpenAI

    # Anthropic Messages API (`/messages`) format.
    Anthropic
  end

  # Connection & request configuration for an OpenAI-compatible or Anthropic Messages API endpoint.
  struct Config
    include JSON::Serializable

    DEFAULT_ANTHROPIC_VERSION = "2023-06-01"

    property base_url : String = "https://api.openai.com/v1"
    property model : String = "gpt-4.1-mini"
    property api_key : String = ""
    property timeout_seconds : Int32 = 90
    property user_agent : String = "llm_client.cr/#{LlmClient::VERSION}"
    property api_format : ApiFormat = ApiFormat::Auto
    property anthropic_version : String = DEFAULT_ANTHROPIC_VERSION

    def initialize(
      @base_url : String = "https://api.openai.com/v1",
      @model : String = "gpt-4.1-mini",
      @api_key : String = "",
      @timeout_seconds : Int32 = 90,
      @user_agent : String = "llm_client.cr/#{LlmClient::VERSION}",
      @api_format : ApiFormat = ApiFormat::Auto,
      @anthropic_version : String = DEFAULT_ANTHROPIC_VERSION,
    )
    end

    # Resolves `ApiFormat::Auto` to either `ApiFormat::Anthropic` or `ApiFormat::OpenAI`.
    def resolved_api_format : ApiFormat
      return @api_format unless @api_format.auto?

      url = @base_url.strip.downcase.rstrip('/')
      if url.includes?("anthropic.com") || url.ends_with?("/messages")
        ApiFormat::Anthropic
      else
        ApiFormat::OpenAI
      end
    end

    def anthropic? : Bool
      resolved_api_format.anthropic?
    end

    # Local LLM servers (Ollama, LM Studio, vLLM, local proxies) do not require an API key.
    def local_endpoint? : Bool
      url = @base_url.downcase
      url.includes?("localhost") || url.includes?("127.0.0.1") || url.includes?("::1")
    end

    def ready? : Bool
      !@base_url.strip.empty? && !@model.strip.empty? && (local_endpoint? || !@api_key.strip.empty?)
    end
  end
end
