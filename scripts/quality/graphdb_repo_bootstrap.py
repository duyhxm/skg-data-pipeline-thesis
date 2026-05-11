#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Optional

import requests


REPO_CONFIG_TTL_TEMPLATE = """@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#>.
@prefix rep: <http://www.openrdf.org/config/repository#>.
@prefix sr: <http://www.openrdf.org/config/repository/sail#>.
@prefix sail: <http://www.openrdf.org/config/sail#>.
@prefix graphdb: <http://www.ontotext.com/config/graphdb#>.

[] a rep:Repository ;
    rep:repositoryID "{repository_id}" ;
    rdfs:label "{repository_label}" ;
    rep:repositoryImpl [
        rep:repositoryType "graphdb:SailRepository" ;
        sr:sailImpl [
            sail:sailType "graphdb:Sail" ;

            graphdb:read-only "false" ;
            graphdb:ruleset "empty" ;
            graphdb:disable-sameAs "true" ;
            graphdb:check-for-inconsistencies "false" ;

            graphdb:enable-context-index "true" ;
            graphdb:enablePredicateList "true" ;
            graphdb:enable-fts-index "false" ;

            graphdb:query-timeout "0" ;
            graphdb:throw-QueryEvaluationException-on-timeout "false" ;
            graphdb:query-limit-results "0" ;
        ]
    ].
"""


@dataclass(frozen=True)
class RepoInfo:
    repo_id: str
    uri: str
    title: str


def _endpoint(base: str) -> str:
    return base.rstrip("/")


def list_repositories(endpoint: str, auth: Optional[tuple[str, str]]) -> list[RepoInfo]:
    url = f"{_endpoint(endpoint)}/rest/repositories"
    response = requests.get(url, timeout=20.0, auth=auth)
    response.raise_for_status()
    payload: list[dict[str, Any]] = response.json()
    repos: list[RepoInfo] = []
    for item in payload:
        repo_id = str(item.get("id") or "")
        if not repo_id:
            continue
        repos.append(
            RepoInfo(
                repo_id=repo_id,
                uri=str(item.get("uri") or ""),
                title=str(item.get("title") or ""),
            )
        )
    return repos


def repository_exists(endpoint: str, repo_id: str, auth: Optional[tuple[str, str]]) -> bool:
    return any(repo.repo_id == repo_id for repo in list_repositories(endpoint, auth=auth))


def delete_repository(endpoint: str, repo_id: str, auth: Optional[tuple[str, str]]) -> None:
    url = f"{_endpoint(endpoint)}/rest/repositories/{repo_id}"
    response = requests.delete(url, timeout=30.0, auth=auth)
    if response.status_code in (200, 202, 204, 404):
        return
    response.raise_for_status()


def create_repository(
    endpoint: str,
    repo_id: str,
    label: str,
    auth: Optional[tuple[str, str]],
) -> None:
    url = f"{_endpoint(endpoint)}/rest/repositories"
    ttl = REPO_CONFIG_TTL_TEMPLATE.format(repository_id=repo_id, repository_label=label)
    files = {
        "config": ("repo-config.ttl", ttl.encode("utf-8"), "text/turtle"),
    }
    response = requests.post(url, files=files, timeout=30.0, auth=auth)
    try:
        response.raise_for_status()
    except requests.HTTPError:
        raise requests.HTTPError(
            f"{response.status_code} {response.reason}: {response.text}",
            response=response,
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap a GraphDB repository via REST API.")
    parser.add_argument(
        "--endpoint",
        default="http://localhost:7200",
        help="GraphDB endpoint base URL (default: http://localhost:7200)",
    )
    parser.add_argument(
        "--repo-id",
        default="skg-rdfstar-smoke",
        help="Repository id to create/delete (default: skg-rdfstar-smoke)",
    )
    parser.add_argument(
        "--label",
        default="SKG RDF-Star Smoke",
        help="Repository label (default: SKG RDF-Star Smoke)",
    )
    parser.add_argument(
        "--action",
        choices=["create", "delete", "recreate", "exists"],
        default="recreate",
        help="Action to run (default: recreate)",
    )
    parser.add_argument("--user", default=None, help="Optional GraphDB username")
    parser.add_argument("--password", default=None, help="Optional GraphDB password")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    auth = (args.user, args.password or "") if args.user else None

    if args.action == "exists":
        print("true" if repository_exists(args.endpoint, args.repo_id, auth=auth) else "false")
        return 0

    if args.action in ("delete", "recreate"):
        delete_repository(args.endpoint, args.repo_id, auth=auth)

    if args.action in ("create", "recreate"):
        if not repository_exists(args.endpoint, args.repo_id, auth=auth):
            create_repository(args.endpoint, args.repo_id, args.label, auth=auth)

    print(f"repo_id={args.repo_id} action={args.action} ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))

