---
title: Security and Access Control
date: 2024-04-22
---
## Encryption in transit
TLS is enabled by default in HelixDB 3.x. Certificates are rotated with the helix certs rotate command.

## Roles
Access control uses three built-in roles: reader, writer, and admin. Custom roles are an enterprise feature.

## Audit
Every failed login attempt is written to the security log.
