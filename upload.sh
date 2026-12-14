#!/bin/sh
set -e
rsync -avz \
  --rsync-path="mkdir -p ~/pl/ext/alife-campaign && rsync" \
  --include='*.md' \
  --include='serve.py' \
  --include='src/' \
  --include='src/**' \
  --include='experiments/' \
  --include='experiments/**' \
  --include='web/' \
  --include='web/**' \
  --include='results/' \
  --include='results/*.json' \
  --include='results/*.png' \
  --include='results/*.csv' \
  --exclude='*' \
  /Users/aosman/alife-campaign/ \
  aosman@s3dflogin.slac.stanford.edu:~/pl/ext/alife-campaign/
