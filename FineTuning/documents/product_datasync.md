# DataSync — Product Guide

*Document owner: Data team · Current version: 3.4 · Classification: Public*

## What it does

DataSync replicates data between databases, data warehouses and SaaS applications. You choose a
source, a destination and a schedule; DataSync handles the initial load, incremental updates, schema
changes and retries.

## Plans and pricing

| Plan | Price | Monthly rows | Shortest sync interval | Highlights |
| --- | --- | --- | --- | --- |
| Team | $149 per month | up to 10 million | 15 minutes | 140+ connectors, email alerts |
| Business | $499 per month | up to 200 million | 1 minute | Column masking, webhooks, role-based access |
| Enterprise | Custom pricing | unlimited | continuous (CDC) | Private networking, SSO, 99.95% SLA |

A "row" is one inserted or updated record delivered to a destination. Deleted rows are not counted.
If a plan's monthly row limit is exceeded, pipelines keep running and the overage is billed at
$12 per additional million rows.

## Connectors

DataSync ships with more than 140 connectors. The most used sources are PostgreSQL, MySQL, SQL
Server, MongoDB and Salesforce. The most used destinations are Snowflake, BigQuery, Databricks and
Amazon Redshift. Version 3.4 added destinations for vector databases.

## How a pipeline handles schema changes

When a source table gains, loses or changes a column, DataSync detects **schema drift**.

- With **auto-evolve** on, the change is applied to the destination automatically and the pipeline
  continues. Auto-evolve is on by default for pipelines created in version 3.4 or later.
- With auto-evolve off, the pipeline pauses and raises error DS-4071 until someone reviews the change.

Dropped columns are never deleted from the destination automatically; they are kept and filled with
nulls for new rows.

## Limits

- Maximum row size: 16 MB.
- Maximum columns per table: 2,000.
- Pipelines per workspace: 50 on Team, 500 on Business, unlimited on Enterprise.

## Error codes

| Code | Meaning | What to do |
| --- | --- | --- |
| DS-4032 | Destination quota exceeded | The destination refused the write. Increase the quota at the destination; the pipeline resumes on the next run. |
| DS-4071 | Schema drift detected, pipeline paused | Open Pipelines → Schema → Review and approve or reject the change, or turn on auto-evolve. |
| DS-4099 | Connector authentication expired | Re-authenticate the connector. Common after a password or key rotation at the source. |
| DS-4120 | Row larger than 16 MB skipped | The row is written to the quarantine table. Reduce the row size at the source or exclude the column. |

## Ownership and support

DataSync is built and operated by the **Data team**. Tickets about DataSync are routed to the Data
team's on-call engineer.
