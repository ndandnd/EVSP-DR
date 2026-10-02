#!/usr/bin/env bash
# Re-fetch the full GERAD MDEVSP instance zip (22,391,800 bytes, 13,780 entries, 2,750 instances) and
# verify it against the sha256 recorded on 2026-10-02.  Extracts into $1 (default: ./full, git-ignored by
# convention -- do not commit the 117 MB extraction).
set -euo pipefail
DEST="${1:-$(dirname "$0")/full}"
URL="https://www.gerad.ca/~guyd/MDEVSP/dataArticleJuliette.zip"
SHA="f825786c4939b12734dfe9c73fa213e0d03d9653f5fa5bb43653c6ddd3b47bfb"
mkdir -p "$DEST"
curl -sSL --fail -o "$DEST/dataArticleJuliette.zip" "$URL"
echo "$SHA  $DEST/dataArticleJuliette.zip" | shasum -a 256 -c -
unzip -q -o "$DEST/dataArticleJuliette.zip" -d "$DEST"
echo "extracted to $DEST/dataArticleJuliette"
