Zixuan.Wang — Sunset coast homepage

Static HTML/CSS/JavaScript website for GitHub Pages. No build step, CDN, external fonts or backend.
Local preview: serve this directory with any static HTTP server, then open the localhost address. Use HTTP so the parent controller can access the same-origin SVG document.

The hero scene uses directly authored SVG/SMIL/CSS. Music is off until a visitor clicks Play music. Scene and audio have independent pause controls. Reduced-motion preference starts the scene still.

Original track: Sunset Pedal,104 BPM,16 bars,36.923 seconds. Composed and synthesised through Codex-assisted Python/NumPy code; no dedicated music model or sampled recordings. Source and composition record are in assets. The WAV master is outside this publishable folder in ../audio.

The first prompt-only pelican sample is retained unchanged as assets/pelican-test.svg. The coastal illustration is a separate directed revision. Exact underlying AI model version was not recorded; attribution is Codex (OpenAI).

Only this site directory is intended for the public website. Coursework experiment captures, reports and student identifiers are kept outside it.

Recreate the music: install numpy and imageio-ffmpeg, then run python assets/generate-sunset-funk.py --output-dir ./sunset-funk-output. This portable copy places generated files under the explicit output folder. Its synthesis produces the same byte-identical WAV as the original production script.
