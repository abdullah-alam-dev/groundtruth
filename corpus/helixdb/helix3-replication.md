---
title: Replication in HelixDB 3.x
date: 2024-04-22
---
## Topology
HelixDB 3.x uses Raft consensus replication. A cluster supports at most 7 voting replicas.

## Failover
Failover is automatic. A new leader is elected within 10 seconds after the old leader stops responding.

## Consistency
Reads are linearizable by default because they are served by the current leader.
