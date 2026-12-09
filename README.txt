Zixuan.Wang — Sunset coast homepage

Static HTML/CSS/JavaScript website for GitHub Pages. No build step, CDN, external fonts or backend.
Local preview: serve this directory with any static HTTP server, then open the localhost address. Use HTTP so the parent controller can access the same-origin SVG document.

The fiery red coastal sunset uses directly authored SVG, SMIL and CSS. Music is off until a visitor clicks Play music. Scene and audio have independent pause controls. Reduced-motion preference starts the scene still.

Sunset Pedal is a 104 BPM jazz funk loop. Its 16 bars last 36.923 seconds and feature syncopated bass and drums with softly voiced acoustic-style piano. The original arrangement and instruments are synthesised in Python with Codex assistance. Source and composition record are in assets. The WAV master is outside this publishable folder in ../audio/jazz-funk.

The first prompt-only pelican sample is retained unchanged as assets/pelican-test.svg. The coastal illustration is a separate directed revision. Exact underlying AI model version was not recorded; attribution is Codex (OpenAI).

Only this site directory is intended for the public website. Coursework experiment captures, reports and student identifiers are kept outside it.

Recreate the music: install numpy and imageio-ffmpeg, then run python assets/generate-sunset-funk.py --output-dir ./sunset-jazz-funk-output. The rendered MP3 is written under site/assets in the selected output folder.
