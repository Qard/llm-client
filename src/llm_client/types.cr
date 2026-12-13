require "llm-tool"

module LlmClient
  class Error < Exception
  end

  struct ToolSpec
    getter name : String
    getter description : String
    getter parameters_json : String

    def initialize(@name : String, @description : String, @parameters_json : String)
    end

    def self.from_tool(tool : LLM::Tool) : self
      new(tool.name, tool.description, tool.input_schema)
    end
  end

  struct ToolCall
    getter id : String
    getter name : String
    getter arguments_json : String

    def initialize(@id : String, @name : String, @arguments_json : String)
    end
  end

  struct Message
    getter role : String # "system" | "user" | "assistant" | "tool"
    getter content : String?
    getter tool_call_id : String?
    getter tool_name : String?
    getter tool_calls : Array(ToolCall)

    def initialize(
      @role : String,
      @content : String? = nil,
      @tool_call_id : String? = nil,
      @tool_calls : Array(ToolCall) = [] of ToolCall,
      @tool_name : String? = nil,
    )
    end
  end

  struct CompletionResult
    getter content : String
    getter tool_calls : Array(ToolCall)
    getter finish_reason : String
    getter prompt_tokens : Int32
    getter completion_tokens : Int32

    def initialize(
      @content : String,
      @tool_calls : Array(ToolCall) = [] of ToolCall,
      @finish_reason : String = "stop",
      @prompt_tokens : Int32 = 0,
      @completion_tokens : Int32 = 0,
    )
    end
  end

  # Metadata for a model returned by `Client#list_models`.
  struct ModelInfo
    getter id : String
    getter display_name : String?
    getter owned_by : String?
    getter description : String?
    getter input_token_limit : Int32?
    getter output_token_limit : Int32?

    def initialize(
      @id : String,
      @display_name : String? = nil,
      @owned_by : String? = nil,
      @description : String? = nil,
      @input_token_limit : Int32? = nil,
      @output_token_limit : Int32? = nil,
    )
    end
  end
end
