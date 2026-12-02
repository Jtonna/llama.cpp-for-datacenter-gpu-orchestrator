#!/usr/bin/env bash
# Print the full sha of the fork commit whose source a release builds
# (.github/potluck/source.env), after checking that it may be built with the
# recipe of the checked-out commit.
#
#   .github/potluck/source-commit.sh [repo-dir]
#
# With SOURCE_COMMIT empty it prints HEAD. Otherwise SOURCE_COMMIT must be an
# ancestor of HEAD, and every file that differs between the two must be under
# .github/ or docs/, or end in .md: the llama code is then exactly the source
# commit's. Exits non-zero, saying why, when that does not hold.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=${1:-$(cd "$here/../.." && pwd)}

SOURCE_COMMIT=""
# shellcheck source=source.env
. "$here/source.env"

head=$(git -C "$repo" rev-parse --verify HEAD)
if [ -z "$SOURCE_COMMIT" ]; then
  echo "$head"
  exit 0
fi

if ! [[ "$SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  echo "source.env: SOURCE_COMMIT must be a full 40-character sha, got '$SOURCE_COMMIT'" >&2
  exit 1
fi
if ! git -C "$repo" cat-file -e "$SOURCE_COMMIT^{commit}" 2>/dev/null; then
  echo "source.env: commit $SOURCE_COMMIT is not in this checkout (full history needed)" >&2
  exit 1
fi
if ! git -C "$repo" merge-base --is-ancestor "$SOURCE_COMMIT" "$head"; then
  echo "source.env: $SOURCE_COMMIT is not an ancestor of HEAD $head" >&2
  exit 1
fi
bad=$(git -C "$repo" diff --name-only "$SOURCE_COMMIT" "$head" | grep -Ev '^(\.github/|docs/)|\.md$' || true)
if [ -n "$bad" ]; then
  echo "source.env: HEAD changes files outside .github/, docs/ and *.md since $SOURCE_COMMIT, so it is not a rebuild of that source; empty SOURCE_COMMIT to build HEAD. Files:" >&2
  echo "$bad" >&2
  exit 1
fi
echo "$SOURCE_COMMIT"
