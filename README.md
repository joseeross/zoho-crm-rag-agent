# Zoho CRM RAG Agent

A retrieval-augmented conversational agent that answers CRM questions and
takes CRM actions through Claude's native function-calling (tool use), backed
by a small in-memory RAG index over CRM knowledge (policies, FAQs, field
definitions).

## What this demonstrates

- **Native function calling**: the agent exposes typed tools
  (`search_contacts`, `get_deal_status`, `create_lead`) that Claude decides
  to call based on the user's message — no manual intent classification.
- **RAG over CRM knowledge**: a TF-IDF retriever (`scikit-learn`) pulls the
  most relevant policy/FAQ snippets into context before Claude answers, so
  responses are grounded instead of guessed.
- **A real, swappable CRM client boundary**: `crm/client.py` defines the
  interface a live Zoho CRM integration would implement
  (`ZohoCRMClient`, using Zoho's REST API + OAuth refresh-token flow). This
  repo ships with `MockCRMClient`, seeded with sample data, so the whole
  thing runs end-to-end with no credentials. Swapping in the real client is
  a one-line change (see `agent/tools.py`).

## Why it's mocked, not "live"

This is a self-directed portfolio build, not a client deliverable — there's
no live Zoho org to connect it to. The mock client implements the exact
method signatures a real one would (see `crm/client.py` docstrings), so the
integration point is real even though the data behind it is sample data.

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...   # optional — falls back to a offline
                                    # retrieval-only demo mode without it
python -m agent.cli
```

Example session (offline demo mode, no API key):

```
> what's the status of the Acme Corp deal?
[tool call] get_deal_status(company="Acme Corp")
Acme Corp — "Website Redesign" deal is in stage "Negotiation",
$18,400, expected close 2026-10-15.

> what's our refund policy on annual contracts?
[retrieved: policy_refunds.md, score=0.71]
Annual contracts are refundable pro-rata within the first 30 days;
after that, refunds are handled case-by-case by the account owner.
```

## Layout

```
agent/
  cli.py          entry point, conversation loop
  claude_client.py thin wrapper around the Anthropic Messages API
  tools.py        tool schemas + dispatch to the CRM client
  rag.py          TF-IDF retriever over data/knowledge/
crm/
  client.py       ZohoCRMClient interface + MockCRMClient implementation
data/
  knowledge/      CRM policy/FAQ documents used for retrieval
  seed_crm.json   sample contacts/deals for the mock client
tests/
  test_rag.py     retrieval correctness
  test_tools.py   tool dispatch + mock CRM behavior
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Stack

Python · Anthropic Messages API (tool use) · scikit-learn (TF-IDF retrieval)
· unittest
