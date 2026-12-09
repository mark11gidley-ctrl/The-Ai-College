# Scraping policy (no scraper is built)

Decision: no scraper exists. Sites, frequency, and volume have not been approved. This document records the rules any future scraper must follow, so the policy is set before the code.

Rules:
1. Respect `robots.txt` and each site's terms of service. Stop if either forbids the fetch.
2. Fetch only public pages. Never use a login, a session cookie, or a paywalled page.
3. Rate-limit per domain. Default: one request every 5 seconds per domain.
4. Store the source URL and fetch date with every record.
5. Strip personal information before training: run `data scan-pii`, and redact before classification.
6. Classify scraped data as `scraped`. It cannot be sent to hosted APIs.
7. Honor takedown requests: delete the source's records with `aistudio data delete` and log the request.
