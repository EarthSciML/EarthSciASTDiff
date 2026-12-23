"""Check the PR gate in workflows that also run on other events."""

from pathlib import Path

import yaml


def test_approval_only_on_pull_requests():
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    for workflow, dependent in (
        ("conformance", "resolve"),
        ("docs", "plan"),
        ("lint", "lint"),
        ("upstream-main", "bindings"),
    ):
        jobs = yaml.safe_load((workflows / f"{workflow}.yml").read_text())["jobs"]
        assert jobs["approve"]["if"] == "github.event_name == 'pull_request'", workflow
        assert jobs[dependent]["needs"] == "approve", workflow
        assert jobs[dependent]["if"] == (
            "${{ !cancelled() && (needs.approve.result == 'success' || "
            "(github.event_name != 'pull_request' && needs.approve.result == 'skipped')) }}"
        ), workflow
