require "json"
require "./version"

module LlmClient
  # Wire protocol format for the target LLM endpoint.
  enum ApiFormat
    # Automatically selects `Anthropic` (`anthropic.com` / `/messages`),
    # `Gemini` (`generativelanguage.googleapis.com` non-OpenAI / `:generateContent`),
    # `OpenAIResponses` (`/responses`), or `OpenAI` (`/chat/completions`).
    Auto

    # OpenAI-compatible `/chat/completions` format (OpenAI, OpenRouter, Ollama, LM Studio, vLLM, etc.).
    OpenAI

    # OpenAI Responses API (`/responses`) format.
    OpenAIResponses

    # Anthropic Messages API (`/messages`) format.
    Anthropic

    # Google Gemini native `generateContent` REST API format.
    Gemini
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
    property reasoning_effort : String? = nil

    def initialize(
      @base_url : String = "https://api.openai.com/v1",
      @model : String = "gpt-4.1-mini",
      @api_key : String = "",
      @timeout_seconds : Int32 = 90,
      @user_agent : String = "llm_client.cr/#{LlmClient::VERSION}",
      @api_format : ApiFormat = ApiFormat::Auto,
      @anthropic_version : String = DEFAULT_ANTHROPIC_VERSION,
      @reasoning_effort : String? = nil,
    )
    end

    # Resolves `ApiFormat::Auto` to a concrete `ApiFormat`.
    def resolved_api_format : ApiFormat
      return @api_format unless @api_format.auto?

      url = @base_url.strip.downcase.rstrip('/')
      if url.includes?("anthropic.com") || url.ends_with?("/messages")
        ApiFormat::Anthropic
      elsif (url.includes?("generativelanguage.googleapis.com") && !url.includes?("/openai")) || url.ends_with?(":generatecontent")
        ApiFormat::Gemini
      elsif url.ends_with?("/responses")
        ApiFormat::OpenAIResponses
      else
        ApiFormat::OpenAI
      end
    end

    def anthropic? : Bool
      resolved_api_format.anthropic?
    end

    def gemini? : Bool
      resolved_api_format.gemini?
    end

    def openai_responses? : Bool
      resolved_api_format.open_ai_responses?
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
