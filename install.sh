#!/usr/bin/env bash
# Symlink the in-repo skills into ~/.claude/skills/ so Claude Code can
# discover them. Run once after cloning; safe to re-run (replaces stale
# symlinks, leaves real directories alone).
#
# Mirrors the quark-agent-assets install pattern so muscle memory carries
# over: skill source lives in this repo under `skills/`, the runtime
# location is a symlink into `~/.claude/skills/`.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILLS_SRC="$REPO_ROOT/skills"
SKILLS_DST="$HOME/.claude/skills"

if [[ ! -d "$SKILLS_SRC" ]]; then
    echo "no skills/ directory in $REPO_ROOT — nothing to install" >&2
    exit 1
fi

mkdir -p "$SKILLS_DST"

installed=0
for src in "$SKILLS_SRC"/*/; do
    [[ -d "$src" ]] || continue
    name="$(basename "$src")"
    dst="$SKILLS_DST/$name"

    if [[ -L "$dst" ]]; then
        # Existing symlink — point it at this repo (replaces any prior install
        # from a different clone path).
        ln -sfn "$src" "$dst"
        echo "↻ relinked $name → $src"
    elif [[ -e "$dst" ]]; then
        # Real directory or file at the destination — refuse to clobber.
        echo "⚠ $dst exists and is NOT a symlink; remove it manually then re-run" >&2
        continue
    else
        ln -s "$src" "$dst"
        echo "✓ installed $name → $src"
    fi
    installed=$((installed + 1))
done

echo
echo "$installed skill(s) installed under $SKILLS_DST"

# ── ljg-skills plugin (ljg-paper-river / ljg-read / ljg-paper) ──────────────
# paper-interpret and scripts/gen_paper_river.sh hand off to these generic
# skills. Idempotent: skipped if already installed. Set SKIP_LJG=1 to opt out
# (e.g. offline). A failure here only warns — the in-repo skills still work.
LJG_MARKETPLACE="lijigang/ljg-skills"
LJG_PLUGIN="ljg-skills@ljg-skills"
if [[ "${SKIP_LJG:-0}" == "1" ]]; then
    echo "· SKIP_LJG=1 — not installing $LJG_PLUGIN"
elif ! command -v claude >/dev/null 2>&1; then
    echo "⚠ 'claude' CLI not found — install $LJG_PLUGIN manually:" >&2
    echo "    /plugin marketplace add $LJG_MARKETPLACE" >&2
    echo "    /plugin install $LJG_PLUGIN" >&2
elif claude plugin list 2>/dev/null | grep -q "$LJG_PLUGIN"; then
    echo "· $LJG_PLUGIN already installed"
else
    echo "Installing $LJG_PLUGIN ..."
    if claude plugin marketplace add "$LJG_MARKETPLACE" \
        && claude plugin install "$LJG_PLUGIN"; then
        echo "✓ installed $LJG_PLUGIN"
    else
        echo "⚠ could not install $LJG_PLUGIN — run the two /plugin commands above manually" >&2
    fi
fi
echo
echo "Next: start a fresh Claude Code session in this repo so the skill is"
echo "picked up. Trigger paper-triage with \"triage papers\" or \"/paper-triage\"."
