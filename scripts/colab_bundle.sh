#!/bin/sh
# Pack what a Colab runtime needs into one file, data/cache/colab/maia3-ft-colab.tar.gz: the code as it is in the
# working tree (the repo is private, so the runtime cannot clone it), the September games and the 79M labels so far.
# It is then uploaded as the one file of the release `colab-bundle` of the private GitHub repo, from where
# colab/run_79m.ipynb downloads it with a token. `--local` skips the upload.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/cache/colab
{ git ls-files -co --exclude-standard; ls data/cache/games_2026-09.jsonl data/cache/deep_labels/79m-eps0.05*.jsonl; } \
  | while read -r f; do [ -e "$f" ] && echo "$f"; done \
  | tar czf data/cache/colab/maia3-ft-colab.tar.gz -T -
ls -lh data/cache/colab/maia3-ft-colab.tar.gz
[ "$1" = "--local" ] && exit 0
gh release view colab-bundle >/dev/null 2>&1 || gh release create colab-bundle --title "Colab bundle" \
  --notes "Code, September games and 79M labels for colab/run_79m.ipynb. Replaced by scripts/colab_bundle.sh." --latest=false
gh release upload colab-bundle data/cache/colab/maia3-ft-colab.tar.gz --clobber
