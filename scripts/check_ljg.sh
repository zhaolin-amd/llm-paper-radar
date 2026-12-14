#!/usr/bin/env bash
# Preflight: is the ljg-skills plugin (ljg-paper-river / ljg-read / ljg-paper)
# available? Exit 0 if yes, 1 if not (prints how to fix). Read-only.
# Used by scripts/gen_paper_river.sh and the paper-interpret skill.

# Installed as a plugin, or as a standalone skill dir under ~/.claude/skills.
if command -v claude >/dev/null 2>&1 \
    && claude plugin list 2>/dev/null | grep -q 'ljg-skills'; then
    exit 0
fi
if [[ -e "$HOME/.claude/skills/ljg-paper-river" ]]; then
    exit 0
fi

echo "ljg-skills plugin not found (needed for ljg-paper-river / ljg-read / ljg-paper)." >&2
echo "Fix: run ./install.sh   (or: /plugin marketplace add lijigang/ljg-skills; /plugin install ljg-skills@ljg-skills)" >&2
exit 1
