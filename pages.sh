#!/bin/sh
# Build docs/ (the GitHub Pages folder) from site/.
# site/ is written for the x3d.demo folder layout (../../x3d-mujoco-bridge/...);
# here those relative paths point at the X_ITE CDN and the live x3d.demo pages instead.
set -e
cd "$(dirname "$0")"
rm -rf docs && cp -R site docs && touch docs/.nojekyll
XITE=https://cdn.jsdelivr.net/npm/x_ite@16.7.0/dist/x_ite.min.js
DEMO=https://hagopjay.github.io/x3d.demo/demos
sed -i '' \
  -e "s#../../x3d-mujoco-bridge/v1/vendor/x_ite/x_ite.min.js#$XITE#" \
  -e "s#href=\"../v1/index.html\">four engines, v1</a>.#href=\"$DEMO/rigid-engines/v1/index.html\">four engines, v1</a>. Also here: <a href=\"atlas.html\">engine atlas</a> · <a href=\"deform.html\">deformables</a> · <a href=\"$DEMO/x3d-mujoco-bridge/v2/index.html\">MuJoCo bridge</a>.#" \
  docs/index.html docs/deform.html
