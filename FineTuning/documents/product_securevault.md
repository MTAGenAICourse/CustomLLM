# SecureVault — Product Guide

*Document owner: Security team · Current version: 2.8 · Classification: Public*

## What it does

SecureVault stores secrets — API keys, passwords, certificates and encryption keys — and hands them
to applications at run time, so that secrets never live in source code or configuration files. Every
read and write is recorded in a tamper-evident audit log.

## Plans and pricing

| Plan | Price | Secrets | Highlights |
| --- | --- | --- | --- |
| Standard | $199 per month | up to 1,000 | Automatic rotation, audit log, 30-day log retention |
| Advanced | $599 per month | up to 25,000 | HSM-backed keys, dynamic database credentials, 1-year log retention |
| Enterprise | Custom pricing | unlimited | Dedicated cluster, bring-your-own-key, 99.95% SLA |

## Rotation

By default SecureVault rotates every secret **every 90 days**. The interval can be set per secret
between 1 day and 365 days. Rotation creates a new version and keeps the previous version valid for a
24-hour grace period so that running applications are not interrupted.

## Sealing and unsealing

A vault is **sealed** when its master key is not loaded in memory. A sealed vault cannot serve any
secret. Sealing happens after a restart, after a suspected breach, or when quorum is lost.

To unseal a vault, **3 of the 5 unseal-key holders** must each provide their key share. No single
person can unseal a vault alone.

## Compliance

SecureVault is audited annually for SOC 2 Type II and is certified for ISO/IEC 27001. Customer
secrets are encrypted with AES-256-GCM. Since version 2.8, a hybrid post-quantum key exchange
(ML-KEM) can be enabled per cluster.

## Limits

- Maximum secret size: 1 MB.
- Versions kept per secret: 20.
- API: 1,200 requests per minute on Standard, 6,000 on Advanced.

## Error codes

| Code | Meaning | What to do |
| --- | --- | --- |
| SV-2105 | Rotation job failed | The old secret stays valid. Check that the target system accepts the vault's rotation credentials, then retry. |
| SV-2210 | Seal quorum lost — vault sealed | The vault serves no secrets. Gather 3 of the 5 unseal-key holders and run the unseal procedure. Always a P1 incident. |
| SV-2301 | Audit log sink unreachable | Writes are blocked until the audit sink is reachable again, because unaudited access is not allowed. Restore the sink. |
| SV-2404 | Secret not found or caller not authorised | The same code is returned in both cases so that callers cannot probe which secrets exist. Check the path and the policy. |

## Ownership and support

SecureVault is built and operated by the **Security team**. Tickets about SecureVault are routed to
the Security team's on-call engineer.
