"""CRM client interface + a mock implementation.

The agent codes against `CRMClient`. `MockCRMClient` runs on sample data with
no credentials; `crm.zoho.ZohoCRMClient` talks to a real Zoho CRM account.
`create_crm_client` picks one from the environment.
"""
from __future__ import annotations

import difflib
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class Contact:
    id: str
    name: str
    company: str
    email: str
    phone: str


@dataclass
class Deal:
    id: str
    name: str
    company: str
    stage: str
    amount: Optional[float]
    expected_close: Optional[str]


class CRMError(RuntimeError):
    """A failed CRM call, with a message fit to show the user."""


class CRMWriteUnknown(CRMError):
    """A write whose outcome is unknown: it may have gone through."""


def similar_names(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.85


class CRMClient(ABC):
    """Interface both the mock and the real Zoho client implement."""

    @abstractmethod
    def search_contacts(self, query: str) -> list[Contact]:
        ...

    @abstractmethod
    def find_deals(self, company: str) -> list[Deal]:
        """Deals whose company name contains `company`, most recent first."""
        ...

    @abstractmethod
    def find_duplicate(self, name: str, email: str) -> Optional[Contact]:
        """An existing contact with the same email or, failing that, with the
        same email domain and a similar name."""
        ...

    @abstractmethod
    def create_lead(self, name: str, company: str, email: str) -> str:
        """Returns the new lead's ID."""
        ...


class MockCRMClient(CRMClient):
    """In-memory CRM backed by data/seed_crm.json — no network, no creds."""

    def __init__(self, seed_path: str | None = None):
        seed_path = seed_path or os.path.join(
            os.path.dirname(__file__), "..", "data", "seed_crm.json"
        )
        with open(seed_path, encoding="utf-8") as f:
            seed = json.load(f)
        self._contacts = [Contact(**c) for c in seed["contacts"]]
        self._deals = [Deal(**d) for d in seed["deals"]]
        self._next_id = 1000 + len(self._contacts)

    def search_contacts(self, query: str) -> list[Contact]:
        q = query.lower()
        return [
            c
            for c in self._contacts
            if q in c.name.lower() or q in c.company.lower()
        ]

    def find_deals(self, company: str) -> list[Deal]:
        q = company.lower()
        return [d for d in self._deals if q in d.company.lower()]

    def find_duplicate(self, name: str, email: str) -> Optional[Contact]:
        for c in self._contacts:
            if c.email.lower() == email.lower():
                return c
        domain = email.rpartition("@")[2].lower()
        for c in self._contacts:
            same_domain = c.email.rpartition("@")[2].lower() == domain
            if same_domain and similar_names(c.name, name):
                return c
        return None

    def create_lead(self, name: str, company: str, email: str) -> str:
        self._next_id += 1
        lead_id = f"LEAD-{self._next_id}"
        self._contacts.append(
            Contact(id=lead_id, name=name, company=company, email=email, phone="")
        )
        return lead_id


def create_crm_client() -> CRMClient:
    """The Zoho client if any ZOHO_* credential is set, otherwise the mock."""
    from crm.zoho import REQUIRED_ENV, ZohoCRMClient

    if any(os.environ.get(name) for name in REQUIRED_ENV):
        return ZohoCRMClient.from_env()
    return MockCRMClient()
