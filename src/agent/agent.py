import os
import json
import ast
import re
from typing import Dict, Any, Union
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import ToolMessage, SystemMessage, HumanMessage

from src.models.predict import predict_churn_risk
from src.rag.rag_pipeline import query_retention_playbooks

load_dotenv()


# ==========================================
# Helper: Parse String to Dictionary
# ==========================================

def parse_customer_input(input_data: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Converts various user string formats into a standardized customer profile dictionary."""
    if isinstance(input_data, dict):
        return input_data

    if not isinstance(input_data, str):
        raise ValueError("Input data must be a string or dictionary.")

    # Attempt 1: Direct JSON parse
    try:
        return json.loads(input_data)
    except Exception:
        pass

    # Attempt 2: Python dict literal
    try:
        return ast.literal_eval(input_data)
    except Exception:
        pass

    # Attempt 3: Regex fallback for Key=Value or Key: Value pairs
    pattern = r"([A-Za-z0-9_]+)\s*[:=]\s*['\"]?([^,'\"]+)['\"]?"
    matches = re.findall(pattern, input_data)

    if matches:
        parsed_dict = {}
        for key, val in matches:
            val = val.strip()
            if val.isdigit():
                val = int(val)
            else:
                try:
                    val = float(val)
                except ValueError:
                    pass
            parsed_dict[key] = val
        return parsed_dict

    raise ValueError(f"Could not parse customer profile string: {input_data}")


# ==========================================
# 1. Tools Definition
# ==========================================

@tool
def churn_prediction_tool(customer_profile: Union[str, Dict[str, Any]]) -> str:
    """
    Predicts the churn risk probability for a customer.
    Input MUST contain customer attributes such as Tenure, Contract, MonthlyCharges, PaymentMethod, InternetService.
    Can be passed as a dictionary or a key-value string.
    """
    try:
        profile_dict = parse_customer_input(customer_profile)
        prediction_result = predict_churn_risk(profile_dict)
        
        # Safely extract float probability whether dict or float is returned
        if isinstance(prediction_result, dict):
            churn_prob = prediction_result.get("churn_probability", 0.0)
        else:
            churn_prob = float(prediction_result)

        return f"Predicted Churn Risk Probability: {round(churn_prob * 100, 2)}%"
    except Exception as e:
        return f"Error executing churn_prediction_tool: {str(e)}"


@tool
def playbook_retrieval_tool(query: str) -> str:
    """
    Searches retention playbooks for strategies, scripts, discounts, and customer success guidelines.
    """
    try:
        results = query_retention_playbooks(query, k=3)
        if not results:
            return "NO_PLAYBOOK_FOUND: No relevant retention playbooks found for this query."

        formatted_docs = []
        for res in results:
            source = res.get("source", "Retention Playbook") if isinstance(res, dict) else getattr(res, "metadata", {}).get("source", "Retention Playbook")
            content = res.get("content", str(res)) if isinstance(res, dict) else getattr(res, "page_content", str(res))
            formatted_docs.append(f"--- Source: {source} ---\n{content}")

        return "\n\n".join(formatted_docs)
    except Exception as e:
        return f"Error querying retention playbooks: {str(e)}"


# ==========================================
# 2. Agent System Prompt
# ==========================================

SYSTEM_PROMPT = """You are an AI Customer Retention Specialist for a telecommunications company.

Your goal is to assist retention agents by analyzing customer profiles and finding retention strategies from company playbooks.

You have access to two tools:
1. `churn_prediction_tool`: Calculates the customer's churn risk probability.
2. `playbook_retrieval_tool`: Retrieves retention strategies, discount offers, and agent talk tracks.

INSTRUCTIONS:
- Whenever customer details are provided in the query (e.g. Tenure, Contract, MonthlyCharges, PaymentMethod), call `churn_prediction_tool` first if needed.
- Always call `playbook_retrieval_tool` with key risk factors (e.g., 'month-to-month fiber optic churn retention', 'high monthly charge discount') to get official playbook guidance.
- Synthesize all tool output into a clear, professional response formatted with:
  1. 📊 **Risk Diagnosis**: A quick summary of the churn risk and key drivers.
  2. 🎯 **Retention Strategies**: Actionable offers, plan adjustments, or contract upgrades.
  3. 💬 **Agent Talk Track**: Exact script phrasing the retention agent can use on the call.
- If a query is completely unrelated to telecommunications customer retention, politely state that the topic is outside the scope of retention playbooks.
"""


# ==========================================
# 3. RetentionAgent Execution Runner
# ==========================================

class RetentionAgent:
    def __init__(self):
        self.tools = {
            "churn_prediction_tool": churn_prediction_tool,
            "playbook_retrieval_tool": playbook_retrieval_tool,
        }

        # Uses high-performing, fast Groq model with tool-calling capabilities
        llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            temperature=0.1,
            groq_api_key=os.getenv("GROQ_API_KEY"),
        )

        self.llm_with_tools = llm.bind_tools([churn_prediction_tool, playbook_retrieval_tool])

    def invoke(self, input_payload: Union[str, Dict[str, Any]]) -> Dict[str, str]:
        """
        Invokes the retention agent with support for string or dictionary input schemas.
        Returns a dictionary containing the 'output' key for seamless Streamlit integration.
        """
        # Unpack input whether passed as dict {"input": "..."} or raw string
        if isinstance(input_payload, dict):
            user_text = input_payload.get("input", str(input_payload))
        else:
            user_text = str(input_payload)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_text),
        ]

        try:
            ai_msg = self.llm_with_tools.invoke(messages)
            messages.append(ai_msg)

            max_iterations = 5
            iteration = 0

            while getattr(ai_msg, "tool_calls", None) and iteration < max_iterations:
                iteration += 1
                for tool_call in ai_msg.tool_calls:
                    tool_name = tool_call["name"]
                    
                    # Tool lookup matching
                    selected_tool = self.tools.get(tool_name) or self.tools.get(tool_name.lower())

                    if selected_tool:
                        tool_output = selected_tool.invoke(tool_call["args"])
                    else:
                        tool_output = f"Tool '{tool_name}' not recognized."

                    messages.append(
                        ToolMessage(
                            content=str(tool_output),
                            tool_call_id=tool_call["id"],
                        )
                    )

                ai_msg = self.llm_with_tools.invoke(messages)
                messages.append(ai_msg)

            final_content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            
            if not final_content.strip():
                final_content = "I've analyzed the profile. Based on our retention guidelines, consider offering a contract lock-in discount or adding complimentary Tech Support."

            return {"output": final_content}

        except Exception as e:
            return {"output": f"Agent Execution Error: {str(e)}"}


def get_retention_agent():
    return RetentionAgent()