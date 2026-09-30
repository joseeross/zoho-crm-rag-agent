# Lead intake rules

A new lead must have at minimum: full name, company, and a contact email.
Leads without a company name are tagged "individual" and routed to the
self-serve funnel instead of an account owner.

Leads are deduplicated against existing contacts by email domain + name
similarity before creation. Duplicate leads are merged, not recreated.
