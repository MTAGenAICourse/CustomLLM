# CloudManager Pro — Product Guide

*Document owner: Platform team · Current version: 5.2 · Classification: Public*

## What it does

CloudManager Pro gives one inventory and one cost view across AWS, Azure and Google Cloud. It
connects to each cloud account with read-only credentials, discovers the resources, attributes cost
to teams using tags, and warns you before a budget is exceeded.

## Plans and pricing

| Plan | Price | Cloud accounts | Users | Highlights |
| --- | --- | --- | --- | --- |
| Starter | $99 per month | up to 3 | up to 5 | Inventory, cost dashboard, weekly email report |
| Professional | $299 per month | up to 20 | up to 25 | Budget alerts, webhooks, REST API, daily reports |
| Enterprise | Custom pricing | unlimited | unlimited | SSO, audit export, dedicated support, 99.95% SLA |

Prices are in US dollars and exclude VAT. Annual prepayment and academic discounts are described in
the Billing FAQ. All plans include a 14-day free trial of the Professional plan.

## Service levels

- Starter and Professional: 99.9% monthly availability.
- Enterprise: 99.95% monthly availability, with service credits if the target is missed.
- Cost data is refreshed every 6 hours on Starter, every hour on Professional, and every 15 minutes
  on Enterprise.

## Key features

- **Inventory:** every resource, in every connected account, searchable by tag, region and type.
- **Budgets:** monthly budgets per team or tag, with alerts at 50%, 80% and 100%.
- **Anomaly detection:** flags a service whose daily cost is more than 40% above its 30-day average.
- **Rightsizing suggestions:** lists virtual machines that used less than 10% CPU for 14 days.
- **FinOps export:** FOCUS-format cost export for finance teams (added in version 5.2).

## Limits

- Tags: up to 50 cost-allocation tags per organisation.
- API: 600 requests per minute on Professional, 3,000 on Enterprise. Starter has no API access.
- Data retention: 13 months of cost history on Starter and Professional, 37 months on Enterprise.

## Error codes

| Code | Meaning | What to do |
| --- | --- | --- |
| CM-1042 | Budget alert webhook failed | The webhook is retried 3 times over 15 minutes, then disabled. Fix the endpoint and re-enable it in Settings → Alerts. |
| CM-1310 | Cloud account credentials expired | Re-authorise the account in Settings → Cloud accounts. Cost data stops updating until this is done. |
| CM-1377 | Tag limit reached | Remove unused tags or ask support to review the 50-tag limit (Enterprise only). |
| CM-1500 | Cost data delayed by the cloud provider | No action. The dashboard shows a banner; data backfills automatically. |

## Ownership and support

CloudManager Pro is built and operated by the **Platform team**. Tickets about CloudManager Pro are
routed to the Platform team's on-call engineer.
