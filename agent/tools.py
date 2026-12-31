"""Tool schemas (for Claude's native tool-use) and their dispatch."""
from __future__ import annotations

import re
from dataclasses import asdict

from crm.client import Contact, CRMClient, MockCRMClient

MAX_RESULTS = 20  # keeps tool results, and the data sent to Claude, small

_crm: CRMClient = MockCRMClient()


def use_crm(client: CRMClient) -> None:
    """Sets the CRM that tool calls run against (sample data by default)."""
    global _crm
    _crm = client


TOOL_SCHEMAS = [
    {
        "name": "search_contacts",
        "description": "Search CRM contacts by name or company. Returns names and companies; ask for email or phone only when the question needs them.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "fields": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["email", "phone"]},
                    "description": "Extra contact details to include.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_deal_status",
        "description": "Look up the stage, amount, and expected close date of a company's deals, most recent first. If several companies match, returns their names: ask the user which one they mean.",
        "input_schema": {
            "type": "object",
            "properties": {"company": {"type": "string"}},
            "required": ["company"],
        },
    },
    {
        "name": "create_lead",
        "description": "Create a new CRM lead. If a matching contact already exists, returns that contact instead of creating a duplicate.",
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


def _required(tool_input: dict, field: str) -> str:
    value = tool_input.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field}' is required and must be non-empty text")
    return value.strip()


def _identity(contact: Contact) -> dict:
    return {"id": contact.id, "name": contact.name, "company": contact.company}


def dispatch(tool_name: str, tool_input: dict) -> dict:
    """Runs a tool call and returns a JSON-serializable result for Claude.

    Raises ValueError for an unknown tool or invalid input.
    """
    if tool_name == "search_contacts":
        contacts = _crm.search_contacts(_required(tool_input, "query"))
        extra = tool_input.get("fields") or []
        if not isinstance(extra, list) or not all(f in ("email", "phone") for f in extra):
            raise ValueError("'fields' may only contain 'email' and 'phone'")
        return {
            "total": len(contacts),
            "contacts": [
                {f: getattr(c, f) for f in ("name", "company", *extra)}
                for c in contacts[:MAX_RESULTS]
            ],
        }

    if tool_name == "get_deal_status":
        company = _required(tool_input, "company")
        deals = _crm.find_deals(company)
        exact = [d for d in deals if d.company.lower() == company.lower()]
        deals = exact or deals
        if not deals:
            return {"found": False}
        companies = sorted({d.company for d in deals}, key=str.lower)
        if not exact and len(companies) > 1:
            return {
                "found": False,
                "ambiguous": True,
                "total": len(companies),
                "matching_companies": companies[:MAX_RESULTS],
            }
        return {
            "found": True,
            "total": len(deals),
            "deals": [asdict(d) for d in deals[:MAX_RESULTS]],
        }

    if tool_name == "create_lead":
        name = _required(tool_input, "name")
        company = _required(tool_input, "company")
        email = _required(tool_input, "email")
        if not re.fullmatch(r"[^@\s]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+", email):
            raise ValueError(f"'{email}' is not a valid email address")

        existing = _crm.find_duplicate(name, email)
        if existing is not None:
            return {"created": False, "existing_contact": _identity(existing)}
        return {"created": True, "lead_id": _crm.create_lead(name, company, email)}

    raise ValueError(f"Unknown tool: {tool_name}")
