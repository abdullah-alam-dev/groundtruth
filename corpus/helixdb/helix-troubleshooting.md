---
title: Troubleshooting Common Errors
date: 2024-07-08
---
## HX-104 lease expired
Error HX-104 means a node lost its lease. The usual cause is clock skew of more than 500 milliseconds between nodes, so check NTP first.

## HX-221 read-only mode
Error HX-221 means the node switched to read-only mode because disk usage passed 95 percent. Free space and restart the node.

## HX-310 too many connections
Error HX-310 is returned when max_connections is reached.
