# Support Runbook — Ticket Triage

*Document owner: Customer Success · Effective: 2026-03-01 · Status: CURRENT · Classification: Internal*

Every incoming ticket gets two labels before anyone starts working on it: a **severity** and an
**owning team**. This runbook defines both.

## Severity levels

| Severity | Name | Definition | First response | Updates |
| --- | --- | --- | --- | --- |
| P1 | Critical | A customer's production use of a product is down, data was lost or corrupted, there is a suspected security breach, or a vault is sealed. | 15 minutes, 24/7 | every 30 minutes |
| P2 | High | A major feature is degraded or unavailable for several users and there is no workaround. | 1 hour | every 4 hours |
| P3 | Normal | One user is blocked, or a feature is broken but a workaround exists. | 8 business hours | every 2 business days |
| P4 | Low | A question, a how-to request, a feature request or a billing enquiry. Nothing is broken. | 2 business days | when resolved |

### Rules that override the table

- Error **SV-2210** (vault sealed) is always **P1**, whatever the customer writes.
- A ticket that mentions data loss, corruption or a possible breach is **P1** until an engineer
  confirms otherwise.
- A billing ticket is **P4**, unless the customer's service was suspended for non-payment: then it
  is **P2**.
- When in doubt between two levels, choose the more severe one. Downgrading later is cheap.

## Owning team

| The ticket is about | Team |
| --- | --- |
| CloudManager Pro (inventory, budgets, cost data, CM- error codes) | Platform |
| DataSync (pipelines, connectors, schema drift, DS- error codes) | Data |
| SecureVault (secrets, rotation, sealing, audit log, SV- error codes) | Security |
| Invoices, plans, discounts, refunds, payment methods | Billing |

A ticket that involves two products goes to the team that owns the product that is failing.

## Paging

P1 tickets page the owning team's on-call engineer immediately, at any hour. P2 tickets page during
support hours and are queued otherwise, except for Enterprise customers, who are paged 24/7.

## Support hours

- Tel Aviv: Sunday to Thursday, 08:00 to 18:00 Israel time.
- Berlin: Monday to Friday, 09:00 to 17:00 Central European time.

Together the two offices cover Sunday through Friday. P1 tickets are handled 24/7 by on-call.

## Escalation

If a P1 has no engineer assigned after 15 minutes, the support lead calls the team's manager. If the
incident lasts longer than 2 hours, the VP Customer Success is informed and a customer-facing status
update is published.

## Ticket record format

The triage step writes one record per ticket:

```json
{"product": "DataSync", "severity": "P3", "team": "Data", "summary": "Pipeline paused with DS-4071 after a column was added"}
```

`product` is one of `CloudManager Pro`, `DataSync`, `SecureVault` or `Billing`. `severity` is one of
`P1`, `P2`, `P3`, `P4`. `team` is one of `Platform`, `Data`, `Security`, `Billing`. `summary` is one
sentence of at most 20 words, written in the third person.
