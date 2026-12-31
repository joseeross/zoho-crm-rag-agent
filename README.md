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
- **A swappable CRM client**: the agent codes against the `CRMClient`
  interface. `MockCRMClient` runs on sample data with no credentials, and
  `ZohoCRMClient` talks to a real Zoho CRM account (REST API v8, OAuth
  refresh tokens, COQL queries). Environment variables pick which one runs.
- **Safe tool dispatch**: tool input is validated, bad calls go back to
  Claude as errors it can correct, and leads that match an existing contact
  are not recreated. Creating a lead in a real Zoho account asks first,
  with Zoho automations and cadences switched off for that record.

## Status

This is a self-directed portfolio build, not a client deliverable. The Zoho
client is written from Zoho's v8 documentation and tested against simulated
responses; it has **not yet been run against a live Zoho account**.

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

## Connect a real Zoho account

1. In the [Zoho API console](https://api-console.zoho.com/), create a Self
   Client and generate a code with these scopes:
   `ZohoCRM.coql.READ,ZohoCRM.modules.contacts.READ,ZohoCRM.modules.deals.READ,ZohoCRM.modules.accounts.READ,ZohoCRM.modules.leads.READ,ZohoCRM.modules.leads.CREATE`
2. Exchange the code for a refresh token, following
   [Zoho's OAuth guide](https://www.zoho.com/crm/developer/docs/api/v8/access-refresh.html).
3. Set the variables below, plus `ANTHROPIC_API_KEY`, and run
   `python -m agent.cli`. Never commit these values.

| Variable | Value |
| --- | --- |
| `ZOHO_CLIENT_ID` | from the API console |
| `ZOHO_CLIENT_SECRET` | from the API console |
| `ZOHO_REFRESH_TOKEN` | from step 2 |
| `ZOHO_ACCOUNTS_URL` | only outside the US, e.g. `https://accounts.zoho.eu` |
| `KNOWLEDGE_DIR` | optional: a folder of your own policy `.md` files |

The policies in `data/knowledge/` are fictional and are not used with a real
account. Start with a test account: the agent can create real leads.

### Data sent to Anthropic

In live mode, your questions, matching policy text and the results of CRM
lookups go to Anthropic's API. Lookups send names, companies and deal details;
emails and phone numbers are sent only when a question needs them, or when you
type them yourself. Check that this fits your privacy obligations before using
real customer data.

### Sandbox test

`sandbox/` holds fictional records to import into a **test** Zoho account and a
script that checks sign-in, lookups, paging and duplicate matching against it.
On Windows, follow `sandbox/START-HERE.txt`.

## Layout

```
agent/
  cli.py          entry point, conversation loop
  claude_client.py thin wrapper around the Anthropic Messages API
  tools.py        tool schemas + dispatch to the CRM client
  rag.py          TF-IDF retriever over data/knowledge/
crm/
  client.py       CRMClient interface, MockCRMClient, client selection
  zoho.py         ZohoCRMClient: OAuth, COQL reads, lead creation
data/
  knowledge/      fictional sample policies used for retrieval
  seed_crm.json   sample contacts/deals for the mock client
tests/
  test_cli.py     live loop (faked API), API errors, offline mode
  test_rag.py     retrieval correctness
  test_zoho.py    Zoho client against simulated responses
  test_tools.py   tool dispatch + mock CRM behavior
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Stack

Python · Anthropic Messages API (tool use) · Zoho CRM API v8 · scikit-learn (TF-IDF retrieval)
· unittest
