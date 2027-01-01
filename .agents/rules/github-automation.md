# GitHub Automation Rules

## Purpose
Ensure agents reliably locate and use the GitHub CLI (`gh`) and GitHub MCP tools (`github-sec_mcp`, `github-mcp-server`) without hitting hidden interactive MCP forms, missing `PATH` entries, duplicate issues, or PAT permission errors.

## 1. Locating `gh` CLI (Windows)
`gh` may be installed outside the non-interactive PowerShell `PATH`. Always resolve it in this order before assuming it is missing:

```powershell
$gh = (Get-Command gh -ErrorAction SilentlyContinue).Source
if (-not $gh) {
    $candidates = @(
        "C:\Program Files\GitHub CLI\gh.exe",
        "C:\Program Files (x86)\GitHub CLI\gh.exe",
        "$env:LOCALAPPDATA\Programs\GitHub CLI\gh.exe"
    )
    $gh = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $gh) { throw "gh CLI not found" }
& $gh auth status
```

Known installation on this workstation: `C:\Program Files\GitHub CLI\gh.exe` (use `& $gh ...` in Windows PowerShell 5.1; use `;` instead of `&&`).

> **Credential hygiene:** Never inspect `mcp_config.json` or extract raw PAT tokens. Use the authenticated `gh` keyring session or documented MCP tools only.

## 2. Tool Routing Matrix

| Task | Primary Tool | Notes |
| --- | --- | --- |
| **Create issue** | `gh issue create` | Do **not** use `issue_write(method="create")` on `github-sec_mcp` or `github-mcp-server` — it triggers an invisible interactive elicitation form in this client. |
| **Edit issue** (title, body, labels, assignees) | `gh issue edit` | Same hidden-form issue affects `issue_write(method="update")`. |
| **Close / reopen issue** | `gh issue close` / `gh issue reopen` | MCP fallback: `github-sec_mcp` `update_issue_status` (`status: "Done"` / `"Not planned"` / `"Duplicate"`) closes without an interactive form. |
| **Comment on issue / PR** | `gh issue comment` | MCP `add_issue_comment` also works if the PAT has `Issues: Read and write` (watch for HTTP `403`). |
| **List / read issues & labels** | `gh issue list` / `gh label list` | Or `github-sec_mcp` `list_issues` / `issue_read`. |
| **CodeQL, advisories, Dependabot, secrets, CVE checks** | `github-sec_mcp` | Follow `github-security-triage` skill. `check_dependency_vulnerabilities` accepts at most **30 dependencies per call** — batch larger inventories. |
| **PRs, Actions runs, job logs, REST/GraphQL API** | `gh pr` / `gh run` / `gh api` | Or read-only `github-sec_mcp` / `github-mcp-server` tools (`list_pull_requests`, `actions_list`, `get_job_logs`, etc.). |

## 3. Standard Repository & Deduplication Checks
Always resolve `owner/repo` from `git remote get-url origin` (for Argus: `Atharv-sutar/Argus`).

Before creating **any** issue:
1. List all existing open **and** closed issues to avoid duplicates and avoid touching unrelated issues:
   ```powershell
   & $gh issue list --repo Atharv-sutar/Argus --state all --limit 200 --json number,title,state,labels
   ```
2. Check valid labels before passing `--label`:
   ```powershell
   & $gh label list --repo Atharv-sutar/Argus
   ```
3. Check open code scanning alerts via `github-sec_mcp` `list_code_scanning_alerts` so security findings are not duplicated.

## 4. Issue Operations Reference (`gh` CLI)

```powershell
# Create (pass multiline body via stdin / --body-file - to avoid PowerShell escaping bugs)
$body | & $gh issue create --repo Atharv-sutar/Argus --title "<title>" --label bug --body-file -

# Edit title / body / labels / assignees
& $gh issue edit <num> --repo Atharv-sutar/Argus --title "<new title>" --add-label security
$body | & $gh issue edit <num> --repo Atharv-sutar/Argus --body-file -

# Comment
$comment | & $gh issue comment <num> --repo Atharv-sutar/Argus --body-file -

# Close / Reopen
& $gh issue close <num> --repo Atharv-sutar/Argus --reason completed --comment "<fix summary & commit SHA>"
& $gh issue close <num> --repo Atharv-sutar/Argus --reason "not planned"
& $gh issue reopen <num> --repo Atharv-sutar/Argus

# Query PRs / Actions / raw API
& $gh pr list --repo Atharv-sutar/Argus --state all
& $gh run list --repo Atharv-sutar/Argus --limit 15
& $gh api repos/Atharv-sutar/Argus/code-scanning/alerts
```

For bulk issue creation from Python, invoke `[gh_path, "issue", "create", "--repo", repo, "--title", title, "--body-file", "-"]` with `subprocess.run(..., input=body, text=True, encoding="utf-8")`, deduplicate against live `gh issue list --state all --limit 200 --json title`, and pause ~0.4s between requests to avoid secondary rate limits.

## 5. Error & Permission Reporting
- Never treat an HTTP `403` (`Resource not accessible by personal access token`) or disabled-feature error (e.g., GHAS disabled on `run_secret_scanning`) as "0 alerts" or "succeeded" — report the exact error and missing permission.
- Verify mutations after running them (e.g., `gh issue view <num> --json state,stateReason` or `github-sec_mcp` `issue_read` with `method: "get"`).
