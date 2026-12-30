#!/usr/bin/env bash
# Offline archive check. Do not use a current source tree to validate sealed code.
set -euo pipefail
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE PYTHONPATH
cd "$(dirname -- "$0")/.."
rev=115f9dd5274e9210455f24e555228464864d9c18
git cat-file -e "$rev^{commit}" || {
    echo "Missing $rev. Restore from a full clone or the server's Git bundle." >&2
    exit 1
}
if command -v python3.10 >/dev/null; then
    export PATH="$(dirname "$(command -v python3.10)"):$PATH"
fi
python3 -B -c 'import sys; print("Archive interpreter", sys.version); sys.exit(0 if sys.version_info[:2]==(3,10) else "Use CPython 3.10 (reference 3.10.12). No tolerance overrides.")'
parent=$(mktemp -d)
tree=$parent/archive
cleanup() {
    local rc=$? status
    trap - EXIT
    if [[ -d $tree ]] && [[ $(git -C "$tree" rev-parse HEAD) == "$rev" ]] &&
        status=$(git -C "$tree" status --porcelain --ignored --untracked-files=all) &&
        [[ -z $status ]]; then
        git worktree remove "$tree" && rmdir "$parent" || rc=1
    else
        echo "Archive changed or unreadable, kept $tree" >&2
        rc=1
    fi
    exit "$rc"
}
git worktree add --detach "$tree" "$rev"
trap cleanup EXIT
(
    cd "$tree"
    test -z "$(git status --porcelain --ignored --untracked-files=all)"
    bash scripts/phase17/server/validate.sh
)
