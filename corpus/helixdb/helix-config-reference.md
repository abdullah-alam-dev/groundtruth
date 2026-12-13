---
title: Configuration Reference
date: 2024-04-22
---
## Configuration file
HelixDB reads its settings from helix.toml in the data directory. Changes take effect after a restart.

## Memory and connections
The cache_size_mb option defaults to 512. The max_connections option defaults to 1000 client connections.

## Write-ahead log
The wal_sync option controls durability and defaults to batch. Setting it to always flushes every write to disk.
