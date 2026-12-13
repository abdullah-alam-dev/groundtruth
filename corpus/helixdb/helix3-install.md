---
title: Installing HelixDB 3.x
date: 2024-04-22
---
## System requirements
HelixDB 3.x requires at least 8 GB of RAM and a 64-bit Linux kernel. NVMe storage is strongly recommended.

## Default settings
After installation the server listens on port 7410 by default. Data files are stored in /var/lib/helix.

## Starting the server
Start the service with systemctl start helixd. The first start prompts for an admin password instead of printing one to the log.
