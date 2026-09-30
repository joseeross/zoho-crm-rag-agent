"""Tool schemas (for Claude's native tool-use) and their dispatch."""
from __future__ import annotations

from dataclasses import asdict

from crm.client import CRMClient, MockCRMClient

# Swap MockCRMClient() -> ZohoCRMClient() here once live Zoho credentials
# exist. Nothing else in the agent needs to change — that's the point of
# coding to the CRMClient interface.
_crm: CRMClient = MockCRMClient()

TOOL_SCHEMAS = [
    {
        "name": "search_contacts",
        "description": "Search CRM contacts by name or company.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_deal_status",
        "description": "Look up the current stage, amount, and expected close date of a deal by company name.",
        "input_schema": {
            "type": "object",
            "properties": {"company": {"type": "string"}},
            "required": ["company"],
        },
    },
    {
        "name": "create_lead",
        "description": "Create a new CRM lead.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "company": {"type": "string"},
                "email": {"type": "string"},
            },
            "required": ["name", "company", "email"],
        },
    },
]


def dispatch(tool_name: str, tool_input: dict) -> dict:
    """Runs a tool call and returns a JSON-serializable result for Claude."""
    if tool_name == "search_contacts":
        contacts = _crm.search_contacts(tool_input["query"])
        return {"contacts": [asdict(c) for c in contacts]}

    if tool_name == "get_deal_status":
        deal = _crm.get_deal_status(tool_input["company"])
        if deal is None:
            return {"found": False}
        return {"found": True, "deal": asdict(deal)}

    if tool_name == "create_lead":
        lead_id = _crm.create_lead(
            tool_input["name"], tool_input["company"], tool_input["email"]
        )
        return {"lead_id": lead_id}

    raise ValueError(f"Unknown tool: {tool_name}")
