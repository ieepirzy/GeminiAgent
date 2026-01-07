from dotenv import load_dotenv
import google.genai as genai
from google.genai import types
import os

load_dotenv()

class BaseAgent:
    def __init__(self,model):
        self.model = model
        self.client = genai.Client(api_key = os.getenv("API_KEY"))
        self.tools = {}
        self.tool_declarations = []
        self.history = []

    def add_tool(self,name,description,fn, parameters = None):
        if parameters is None:
            # Empty parameters for tools that don't accept any.
            parameters = {"type": "object",
                         "properties": {}}

        self.tools[name] = fn

        # Create internal gemini compatible tool metadata
        decl = types.FunctionDeclaration(
            name=name,
            description=description,
            parameters=parameters
        )
        self.tool_declarations.append(decl)

    def _generate(self,contents):

        # Config needed to specify which tools there are.
        config = types.GenerateContentConfig(
            tools=[types.Tool(function_declarations=self.tool_declarations)]
            if self.tool_declarations else None
        )

        return self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config
        )
    
    # Run one agentic step
    def run(self, prompt):
        history = [
            types.Content(
                role="user",
                parts=[types.Part(text=prompt)]
            )
        ]

        response = self._generate(history)

        # Find tool call from model response
        part = response.candidates[0].content.parts[0]

        # No tool call → final answer
        if not part.function_call:
            return response.text

        # Tool requested
        tool_name = part.function_call.name
        tool_args = part.function_call.args or {}

        if tool_name not in self.tools:
            raise RuntimeError(f"Unknown tool requested: {tool_name}")

        result = self.tools[tool_name](**tool_args)

        # Executing tool
        tool_response = types.Content(
            role="tool",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name=tool_name,
                        response={"result": result}
                    )
                )
            ]
        )

        # Feed tool result back
        followup = self._generate(history + [tool_response])
        return followup.text