---
title: Monitoring and Metrics
date: 2024-06-14
---
## Metrics endpoint
Each node exposes Prometheus metrics on port 9464 at the /metrics path.

## Key metrics
The helix_replication_lag_seconds metric should trigger an alert when it stays above 30 seconds.

## Logs
Logs are written in JSON format to the log directory and rotated daily.
