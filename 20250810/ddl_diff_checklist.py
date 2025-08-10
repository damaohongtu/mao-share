#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

try:  # Optional dependency for remote diff mode
    import requests  # type: ignore
except Exception:  # pragma: no cover - handled at runtime when remote mode is requested
    requests = None


MAPPER_FILE_PATTERNS = (
    re.compile(r"(^|/)mapper/[^/]+\.xml$", re.IGNORECASE),
    re.compile(r"[^/]*Mapper\.xml$", re.IGNORECASE),
)


@dataclass
class FileDiff:
    path: str
    diff_text: str


def run_git_command(repo_path: Path, args: List[str]) -> Tuple[int, str, str]:
    process = subprocess.Popen(
        ["git", *args],
        cwd=str(repo_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    out, err = process.communicate()
    return process.returncode, out, err


def is_git_available() -> bool:
    try:
        process = subprocess.Popen(
            ["git", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8"
        )
        out, _ = process.communicate(timeout=5)
        return process.returncode == 0 and "git version" in (out or "")
    except Exception:
        return False


def assert_git_repo(repo_path: Path) -> None:
    code, out, err = run_git_command(repo_path, ["rev-parse", "--is-inside-work-tree"])
    if code != 0 or out.strip() != "true":
        raise RuntimeError(f"Not a git repository: {repo_path} (error: {err.strip()})")


def list_changed_files(repo_path: Path, base: str, head: str) -> List[str]:
    # Use triple-dot to compare merge base..head
    code, out, err = run_git_command(repo_path, ["diff", "--name-only", f"{base}...{head}"])
    if code != 0:
        raise RuntimeError(f"Failed to list changed files: {err.strip()}")
    files = [line.strip() for line in out.splitlines() if line.strip()]
    return files


def is_mapper_file(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return any(pattern.search(normalized) for pattern in MAPPER_FILE_PATTERNS)


def filter_mapper_files(paths: Iterable[str]) -> List[str]:
    return [p for p in paths if p.lower().endswith(".xml") and is_mapper_file(p)]


def get_file_diff(repo_path: Path, base: str, head: str, file_path: str, unified: int) -> Optional[str]:
    # Unified context lines are helpful for LLM to infer intent
    args = [
        "diff",
        f"-U{unified}",
        "--no-color",
        "--ignore-blank-lines",
        f"{base}...{head}",
        "--",
        file_path,
    ]
    code, out, err = run_git_command(repo_path, args)
    if code != 0:
        # File might be new or deleted; try showing full diff anyway via show
        return None
    return out if out.strip() else None


def collect_mapper_diffs(repo_path: Path, base: str, head: str, unified: int = 5) -> List[FileDiff]:
    changed = list_changed_files(repo_path, base, head)
    mapper_files = filter_mapper_files(changed)
    file_diffs: List[FileDiff] = []
    for p in mapper_files:
        diff_text = get_file_diff(repo_path, base, head, p, unified=unified)
        if diff_text:
            file_diffs.append(FileDiff(path=p, diff_text=diff_text))
    return file_diffs


# --------------------------- Remote diff (GitHub) ---------------------------

def _parse_host_owner_repo(repo_url: str) -> Tuple[str, str, str, str]:
    """
    Generic parser for git SSH/HTTPS URLs. Returns (host, path_first, path_rest, provider),
    where provider is one of {"github", "gitlab", "unknown"}.
    """
    url = repo_url.strip()
    # Strip trailing .git
    if url.endswith(".git"):
        url = url[:-4]

    # SSH: git@github.com:owner/repo
    m = re.match(r"^git@([^:]+):(.+)$", url)
    if m:
        host = m.group(1)
        path = m.group(2)
    else:
        # HTTPS: https://host/owner/repo
        m = re.match(r"^https?://([^/]+)/(.*)$", url)
        if not m:
            raise ValueError(f"Unsupported repo URL: {repo_url}")
        host, path = m.group(1), m.group(2)

    # Normalize path split
    parts = [p for p in path.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Invalid repository path: {repo_url}")
    path_first = parts[0]
    path_rest = "/".join(parts[1:])

    host_l = host.lower()
    if "github" in host_l:
        provider = "github"
    elif "gitlab" in host_l:
        provider = "gitlab"
    else:
        provider = "unknown"

    return host, path_first, path_rest, provider


def parse_github_repo(repo_url: str) -> Tuple[str, str, str]:
    """
    Returns (api_base, owner, repo).
    Supports https and ssh URLs. For github.com, api_base is https://api.github.com.
    For GitHub Enterprise like https://gh.example.com/owner/repo, api_base becomes https://gh.example.com/api/v3.
    """
    host, owner, path_rest, provider = _parse_host_owner_repo(repo_url)
    if provider != "github":
        raise ValueError("Not a GitHub URL")
    repo = path_rest.split("/")[0]

    api_base = f"https://api.github.com" if host == "github.com" else f"https://{host}/api/v3"
    return api_base, owner, repo


def collect_mapper_diffs_github(repo_url: str, token: str, base: str, head: str) -> List[FileDiff]:
    if requests is None:  # pragma: no cover
        raise RuntimeError(
            "Python package 'requests' not found. Run: pip install -r AI/开发工具/db_ddl_diff_tool/requirements.txt"
        )

    api_base, owner, repo = parse_github_repo(repo_url)
    compare_url = f"{api_base}/repos/{owner}/{repo}/compare/{base}...{head}"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ddl-diff-checklist-tool",
    }

    resp = requests.get(compare_url, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub compare API failed: HTTP {resp.status_code} {resp.text[:200]}")

    data = resp.json()
    files = data.get("files", [])

    file_diffs: List[FileDiff] = []
    for f in files:
        filename = f.get("filename") or ""
        if not filename:
            continue
        if not (filename.lower().endswith(".xml") and is_mapper_file(filename)):
            continue
        patch = f.get("patch")
        if not patch:
            # Could be binary or too large; skip
            continue
        file_diffs.append(FileDiff(path=filename, diff_text=patch))

    return file_diffs


def parse_gitlab_repo(repo_url: str) -> Tuple[str, str]:
    """
    Returns (api_base, project_path_urlencoded).
    Supports https and ssh URLs with multi-level groups.
    For gitlab.com, api_base is https://gitlab.com/api/v4; for self-hosted, https://host/api/v4.
    """
    from urllib.parse import quote

    host, path_first, path_rest, provider = _parse_host_owner_repo(repo_url)
    if provider not in ("gitlab", "unknown"):
        raise ValueError("Not a GitLab URL")
    # Reconstruct full repo path including first segment
    project_path = f"{path_first}/{path_rest}"
    api_base = f"https://gitlab.com/api/v4" if host == "gitlab.com" else f"https://{host}/api/v4"
    return api_base, quote(project_path, safe="")


def collect_mapper_diffs_gitlab(repo_url: str, token: str, base: str, head: str) -> List[FileDiff]:
    if requests is None:  # pragma: no cover
        raise RuntimeError(
            "Python package 'requests' not found. Run: pip install -r AI/开发工具/db_ddl_diff_tool/requirements.txt"
        )

    api_base, project_id = parse_gitlab_repo(repo_url)
    compare_url = f"{api_base}/projects/{project_id}/repository/compare"
    headers = {
        "PRIVATE-TOKEN": token,
        "User-Agent": "ddl-diff-checklist-tool",
    }
    params = {"from": base, "to": head, "straight": "false"}

    resp = requests.get(compare_url, headers=headers, params=params, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"GitLab compare API failed: HTTP {resp.status_code} {resp.text[:200]}")

    data = resp.json()
    diffs = data.get("diffs") or data.get("compare_diffs") or []

    file_diffs: List[FileDiff] = []
    for d in diffs:
        new_path = d.get("new_path") or d.get("new_pathname") or d.get("new_pathname_utf8") or ""
        old_path = d.get("old_path") or ""
        filename = new_path or old_path
        if not filename:
            continue
        if not (filename.lower().endswith(".xml") and is_mapper_file(filename)):
            continue
        patch = d.get("diff")
        if not patch:
            continue
        file_diffs.append(FileDiff(path=filename, diff_text=patch))

    return file_diffs


def build_llm_prompt(base: str, head: str, file_diffs: List[FileDiff]) -> str:
    header = (
        "You are a senior database engineer helping to generate a precise production database change checklist.\n"
        "Context: Spring Boot service using MyBatis mapper XML files. Test environment may contain schema changes not yet applied to production.\n"
        "Task: From the following unified diffs of MyBatis mappers between branches, infer database DDL/DML changes required to synchronize production with test.\n"
        "Focus strictly on DB-impacting changes (tables, columns, indexes, constraints, sequences, default values).\n"
        "Do NOT include changes that only affect queries/result mappings without schema impact.\n\n"
        "Output: Provide a concise Markdown checklist.\n"
        "- Summarize each change with: operation, object, details, safety checks, data backfill plan (if any), execution order, rollback plan.\n"
        "- Provide executable SQL examples when possible.\n"
        "- Call out risky operations (table rename, column type change, drop) and required downtime or online migration strategies.\n\n"
        f"Diff scope: base={base}, head={head}.\n"
        "Below are per-file diffs.\n"
    )

    parts = [header]
    for d in file_diffs:
        parts.append(f"### {d.path}\n")
        parts.append("```diff\n")
        parts.append(d.diff_text.strip())
        parts.append("\n```\n")
    return "".join(parts)


def call_llm(prompt: str, model: Optional[str] = None, base_url: Optional[str] = None) -> str:
    # Defer import via importlib to avoid hard linter dependency
    import importlib
    try:
        openai_mod = importlib.import_module("openai")
        OpenAI = getattr(openai_mod, "OpenAI")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Python package 'openai' not found. Run: pip install -r AI/开发工具/db_ddl_diff_tool/requirements.txt\n"
            "Or use --dry-run to export the prompt."
        ) from exc

    # Support OpenAI-compatible & DeepSeek-compatible endpoints via env:
    # - OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_API_MODEL
    # - Or DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY or DEEPSEEK_API_KEY is not set. Set it in environment or use --dry-run.")

    effective_base_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=effective_base_url)
    model_name = model or os.getenv("OPENAI_API_MODEL") or os.getenv("DEEPSEEK_MODEL") or "gpt-4o-mini"

    messages = [
        {"role": "system", "content": "You produce safe, accurate, minimal production database change plans."},
        {"role": "user", "content": prompt},
    ]
    try:
        resp = client.chat.completions.create(model=model_name, messages=messages, temperature=0.1)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"LLM request failed: {exc}")

    content = resp.choices[0].message.content if resp and resp.choices else ""
    if not content:
        raise RuntimeError("LLM returned empty content")
    return content


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diff MyBatis mapper files between two git refs and generate a DB change checklist via LLM.",
    )
    parser.add_argument("--repo", type=str, default=str(Path.cwd()), help="Path to the local git repository (default: current dir)")
    parser.add_argument(
        "--repo-url",
        type=str,
        default=None,
        help=(
            "Remote repository URL; supports GitHub and GitLab (e.g., https://github.com/org/repo or https://gitlab.com/group/sub/repo). "
            "Enables API diff mode"
        ),
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help=(
            "Access token for remote API (GitHub PAT or GitLab Personal Access Token). Can also use GIT_TOKEN env"
        ),
    )
    parser.add_argument("--base", type=str, default="main", help="Base ref/branch to compare (default: main)")
    parser.add_argument("--head", type=str, default="HEAD", help="Head ref/branch to compare (default: HEAD)")
    parser.add_argument("--unified", type=int, default=5, help="Unified diff context lines (default: 5)")
    parser.add_argument("--dry-run", action="store_true", help="Do not call LLM; only output prompt file")
    parser.add_argument("--model", type=str, default=None, help="LLM model name (overrides OPENAI_API_MODEL)")
    parser.add_argument("--base-url", type=str, default=None, help="LLM base URL (overrides OPENAI_BASE_URL)")
    parser.add_argument("--output-checklist", type=str, default="db_change_checklist.md", help="Path to write the generated checklist")
    parser.add_argument("--output-prompt", type=str, default="db_change_prompt.md", help="Path to write the generated prompt")

    args = parser.parse_args(argv)

    repo_path = Path(args.repo).resolve()

    # Determine mode: remote API vs local git
    file_diffs: List[FileDiff] = []
    if args.repo_url:
        token = args.token or os.getenv("GIT_TOKEN")
        if not token:
            print("Error: --token is required for --repo-url mode (or set GIT_TOKEN).", file=sys.stderr)
            return 2
        try:
            host, _, _, provider = _parse_host_owner_repo(args.repo_url)
            if "github" in provider:
                file_diffs = collect_mapper_diffs_github(args.repo_url, token, args.base, args.head)
            elif "gitlab" in provider or provider == "unknown":
                # Try GitLab for unknown/self-hosted unless clearly github
                file_diffs = collect_mapper_diffs_gitlab(args.repo_url, token, args.base, args.head)
            else:
                # default to GitHub
                file_diffs = collect_mapper_diffs_github(args.repo_url, token, args.base, args.head)
        except Exception as exc:
            print(f"Error: remote diff failed: {exc}", file=sys.stderr)
            return 3
    else:
        # Local mode
        try:
            if not is_git_available():
                print(
                    "Error: git is not available on this machine. Provide --repo-url and --token to use remote API mode.",
                    file=sys.stderr,
                )
                return 2
            assert_git_repo(repo_path)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        try:
            file_diffs = collect_mapper_diffs(repo_path, args.base, args.head, unified=args.unified)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 3

    if not file_diffs:
        print("No MyBatis mapper XML changes detected between refs.")
        return 0

    prompt = build_llm_prompt(args.base, args.head, file_diffs)

    # Always write prompt for auditability
    write_text(Path(args.output_prompt), prompt)
    print(f"Wrote prompt: {Path(args.output_prompt).resolve()}")

    if args.dry_run:
        print("Dry-run enabled; skipping LLM call.")
        return 0

    try:
        checklist_md = call_llm(prompt, model=args.model, base_url=args.base_url)
    except Exception as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        print("Tip: You can re-run with --dry-run and paste the prompt into your preferred LLM.")
        return 4

    write_text(Path(args.output_checklist), checklist_md)
    print(f"Wrote checklist: {Path(args.output_checklist).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


