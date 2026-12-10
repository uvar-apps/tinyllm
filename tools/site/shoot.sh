#!/bin/bash
# Screenshot a page of the website with headless Firefox, in a throwaway profile (never the user's browser).
#   tools/site/shoot.sh URL OUT.png WIDTH HEIGHT [light|dark]
# The site must be served first: python3 -m http.server 8765 --bind 127.0.0.1 (from the repository root).
# The social card: tools/site/shoot.sh http://127.0.0.1:8765/tools/site/og-card.html site/img/og.png 1200 630
set -euo pipefail
url=$1 out=$2 width=$3 height=$4 theme=${5:-light}
profile=$(mktemp -d)
trap 'rm -rf "$profile"' EXIT
# Reduced motion: the page draws its final state (no entrance animations, figure 1 complete).
# 0 = light, 1 = dark: what the page sees as prefers-color-scheme.
dark=0
[ "$theme" = dark ] && dark=1
cat > "$profile/user.js" <<PREFS
user_pref("layout.css.prefers-color-scheme.content-override", $((1 - dark)));
user_pref("ui.systemUsesDarkTheme", $dark);
user_pref("ui.prefersReducedMotion", 1);
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
PREFS
timeout 90 firefox --headless --no-remote --profile "$profile" --window-size="$width,$height" --screenshot "$(realpath -m "$out")" "$url" >/dev/null 2>&1
