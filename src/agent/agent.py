import json
from typing import List, Dict
from src.llm import get_llm_client, GROQ_MODEL
from src.rag.retriever import get_retriever
from src.agent.tools_wrapper import ToolManager

class SupportAgent:
    def __init__(self):
        self.history: List[Dict[str, str]] = []
        self.tools = ToolManager()
        self.retriever = get_retriever()
        
        self.system_prompt = """You are the ZentroMart customer support assistant.
You must follow these rules strictly:
1. Answer from the provided documents. If the answer is not there, offer a human ticket.
2. If the user asks about an order, use the `lookup_order` tool.
3. If `lookup_order` returns `verification_required`, ask the user for their 4-digit phone suffix OR 6-digit pincode. Do not ask for both at once.
4. If verification fails, allow ONE retry. If it fails again, do not share details and offer a human ticket.
5. If you need to calculate a deadline (e.g., refund after 2 days), use the `calc_deadline` tool.
6. Never expose the verification value in your response.
7. Today's date is 20 October 2026."""

    def _normalize_stt_numbers(self, text: str) -> str:
        """Converts spoken number words (e.g., 'six nine') to digits."""
        text = text.lower().replace("pin code", "pincode")
        num_map = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                   "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
        words = text.split()
        result = []
        current_number_block = ""
        for word in words:
            clean_word = word.strip(",.?!")
            if clean_word in num_map:
                current_number_block += num_map[clean_word]
            else:
                if current_number_block:
                    result.append(current_number_block)
                    current_number_block = ""
                result.append(word)
        if current_number_block:
            result.append(current_number_block)
        return " ".join(result)

    def chat(self, user_message: str) -> str:
        # Normalize STT numbers
        user_message = self._normalize_stt_numbers(user_message)
        
        # 1. Retrieve RAG Context
        chunks = self.retriever.search(user_message, k=3)
        context_text = "\n".join([f"[{c.chunk.section_id}] {c.chunk.text}" for c in chunks])
        
        # 2. Add context to the system prompt for this turn
        dynamic_system = self.system_prompt + f"\n\nHere are the relevant documents for this question:\n{context_text}"
        
        # 3. Build messages
        messages = [{"role": "system", "content": dynamic_system}]
        messages.extend(self.history[-6:]) # Keep last 3 turns for context
        
        # Append user message
        messages.append({"role": "user", "content": user_message})
        
        client = get_llm_client()
        tools_schema = self.tools.get_tool_schemas()
        
        # 4. The Tool Calling Loop
        while True:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                tools=tools_schema,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=500, # INCREASED from 300 to prevent empty tool calls
            )
            
            response_message = response.choices[0].message
            tool_calls = response_message.tool_calls
            
            # If the LLM wants to call a tool
            if tool_calls:
                messages.append(response_message)
                
                for tool_call in tool_calls:
                    function_name = tool_call.function.name
                    function_args = json.loads(tool_call.function.arguments)
                    
                    print(f"\n[DEBUG] LLM called tool: {function_name} with {function_args}")
                    
                    # Execute the tool
                    function_response = self.tools.execute_tool(function_name, function_args)
                    print(f"[DEBUG] Tool returned: {function_response}")
                    
                    # Append tool result to messages
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": function_name,
                        "content": json.dumps(function_response),
                    })
                # Loop back to let the LLM read the tool result and generate a final answer
                continue
                
            # If no tool calls, we have the final text response
            reply = response_message.content
            print(f"[DEBUG] LLM Final Response: {reply}")
            
            if not reply or not reply.strip():
                # If Groq returned empty but we just ran a tool, force a fallback based on the tool result
                if len(messages) > 0 and messages[-1]["role"] == "tool":
                     reply = "I looked up your order, but I'm having trouble formulating a response. Could you please clarify your question?"
                else:
                     reply = "I'm sorry, I didn't quite catch that."
            
            # Update history
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "assistant", "content": reply})
            return reply