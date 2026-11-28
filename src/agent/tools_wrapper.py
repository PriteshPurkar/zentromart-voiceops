"""
Wraps the mock tools and handles identity verification logic.
"""
import sys
import json
from src.config import PATHS
from src.agent.date_utils import calculate_business_deadline

# Add the tools directory to sys.path so we can import the provided tools.py
sys.path.append(str(PATHS.tools))
from tools import lookup_order, create_ticket

class ToolManager:
    def __init__(self):
        self.verified_orders = {}
        # NEW: Track failed attempts per order_id in this session
        self.failed_attempts = {}

    def verify_and_lookup(self, order_id: str, verification_value: str = None) -> dict:
        """Attempts to look up an order. Requires verification if not already done."""
        # If we already verified this order in this session, return it
        if order_id in self.verified_orders:
            return self.verified_orders[order_id]

        # Otherwise, call the mock tool (which prompts for verification if needed)
        res = lookup_order(order_id, verification_value=verification_value)
        
        # If it succeeded, cache it
        if res.get("verified"):
            self.verified_orders[order_id] = res
            
        return res

    def create_handover_ticket(self, summary: str, order_id: str = None) -> dict:
        return create_ticket(summary=summary, order_id=order_id)
    
    def calc_deadline(self, start_date: str, business_days: int) -> str:
        """Wrapper for the LLM to call the business day calculator."""
        result = calculate_business_deadline(start_date, business_days)
        return f"The calculated deadline is {result}."
    
    def get_tool_schemas(self) -> list:
        """Returns the JSON schemas for Groq Tool Calling."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "lookup_order",
                    "description": "Look up a ZentroMart order. This tool first requires an order_id. If the order is not yet verified in this conversation, it will prompt for a verification value (4-digit phone suffix or 6-digit pincode).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {
                                "type": "string",
                                "description": "The 8-digit order ID."
                            },
                            "verification_value": {
                                "type": "string",
                                "description": "The 4-digit phone suffix OR 6-digit pincode. Only provide this if the user has just given it to you."
                            }
                        },
                        "required": ["order_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calc_deadline",
                    "description": "Calculate an exact calendar date by adding business days. Use this for refunds, returns, or delivery estimates. Skips Sundays and holidays.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "start_date": {
                                "type": "string",
                                "description": "The starting date in YYYY-MM-DD format. If the user says 'today', use '2026-10-20'."
                            },
                            "business_days": {
                                "type": "integer",
                                "description": "The number of business days to add."
                            }
                        },
                        "required": ["start_date", "business_days"]
                    }
                }
            }
        ]

    def execute_tool(self, tool_name: str, args: dict) -> dict | str:
        """Executes the tool requested by the LLM."""
        if tool_name == "lookup_order":
            return self.verify_and_lookup(
                order_id=args.get("order_id"), 
                verification_value=args.get("verification_value")
            )
        elif tool_name == "calc_deadline":
            from src.agent.date_utils import calculate_business_deadline
            res = calculate_business_deadline(
                start_date=args.get("start_date"),
                business_days=args.get("business_days")
            )
            return {"calculated_date": res}
        return "Unknown tool."