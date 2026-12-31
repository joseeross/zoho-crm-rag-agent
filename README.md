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
- **A swappable CRM client boundary**: `crm/client.py` defines the
  `CRMClient` interface the agent codes against. This repo ships with
  `MockCRMClient`, seeded with sample data, so the whole thing runs
  end-to-end with no credentials. `ZohoCRMClient` is a documented stub: it
  describes the REST + OAuth calls needed but does not implement them.
- **Safe tool dispatch**: tool input is validated, bad calls go back to
  Claude as errors it can correct, and leads that match an existing contact
  are not recreated.

## Why it's mocked, not "live"

This is a self-directed portfolio build, not a client deliverable — there's
no live Zoho org to connect it to. Going live means implementing the
`ZohoCRMClient` methods, then swapping the client in `agent/tools.py`.

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...   # optional: without it, runs an offline
                                  # demo mode with no Claude calls
python -m agent.cli
```

Uses `claude-sonnet-5-6` by default; set `ANTHROPIC_MODEL` to override.

Example session (offline demo mode, no API key):

```
> what's the status of the Acme Corp deal?
Acme Corp — "Website Redesign" deal is in stage "Negotiation", $18,400, expected close 2026-10-15.

> what's our refund policy on annual contracts?
[retrieved: policy_refunds.md, score=0.47]
Annual contracts are refundable pro-rata within the first 30 days of the
contract start date. After the 30-day window, refunds are handled
case-by-case by the account owner and require manager approval.

Monthly contracts are non-refundable for the current billing period but can
be cancelled at any time to stop future charges.

Enterprise contracts follow the terms in the signed order form, which take
precedence over this default policy.
```

## Layout

```
agent/
  cli.py          entry point, conversation loop
  claude_client.py thin wrapper around the Anthropic Messages API
  tools.py        tool schemas + dispatch to the CRM client
  rag.py          TF-IDF retriever over data/knowledge/
crm/
  client.py       CRMClient interface, MockCRMClient, ZohoCRMClient stub
data/
  knowledge/      CRM policy/FAQ documents used for retrieval
  seed_crm.json   sample contacts/deals for the mock client
tests/
  test_cli.py     live loop (faked API), API errors, offline mode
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
