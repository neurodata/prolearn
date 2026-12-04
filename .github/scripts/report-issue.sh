#!/usr/bin/env bash
# Keep one open issue per failing check on main.
#
# Usage: report-issue.sh TITLE OUTCOME LOG
#
# OUTCOME is the step's outcome: success or failure. On failure, open the
# issue titled TITLE, or rewrite its body if it is open, with the run's link
# and the FAILED lines of LOG. On success, close the open issue, if any. Each
# rewrite replaces the body, so a check that stays red adds no comments.
set -euo pipefail
title=$1
outcome=$2
log=$3
run="${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
open=$(gh issue list --state open --search "in:title \"$title\"" \
  --json number,title --jq ".[] | select(.title == \"$title\") | .number" | head -1)
if [ "$outcome" = success ]; then
  if [ -n "$open" ]; then
    gh issue close "$open" --comment "Passing again at ${GITHUB_SHA:0:7}: $run"
  fi
  exit 0
fi
body=$(mktemp)
{
  echo "This check failed on main at ${GITHUB_SHA:0:7}. It blocks no pull request."
  echo "The workflow rewrites this issue at each failing run, and closes it when the check passes."
  echo
  echo "Latest failing run: $run"
  echo
  echo '```'
  grep -E '^(FAILED|ERROR)|not drawn' "$log" | head -40 || echo "(no failure lines; see the run)"
  echo '```'
} > "$body"
if [ -n "$open" ]; then
  gh issue edit "$open" --body-file "$body"
else
  gh issue create --title "$title" --body-file "$body"
fi
