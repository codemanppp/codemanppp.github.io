"use strict";

(() => {
  const object = document.getElementById("pelican-player");
  const scene = document.getElementById("pelican-scene");
  const poster = document.getElementById("pelican-poster");
  const button = document.getElementById("motion-toggle");
  const status = document.getElementById("motion-status");
  const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
  let svg = null;
  let wantsToPlay = !preference.matches;
  let manuallyPaused = false;

  function applyState(announce = false) {
    if (!svg) return;
    const actuallyPlaying = wantsToPlay && !document.hidden;
    svg.classList.toggle("is-paused", !actuallyPlaying);
    if (wantsToPlay) svg.classList.add("motion-allowed");
    if (actuallyPlaying) svg.unpauseAnimations();
    else svg.pauseAnimations();
    button.textContent = wantsToPlay ? "Pause scene" : "Play scene";
    button.setAttribute("aria-label", button.textContent);
    if (announce) status.textContent = wantsToPlay ? "Scene playing." : "Scene paused.";
  }

  function initialize() {
    try {
      const root = object.contentDocument && object.contentDocument.documentElement;
      if (!root || root.localName !== "svg" || typeof root.pauseAnimations !== "function") return;
      svg = root;
      svg.pauseAnimations();
      svg.classList.add("is-paused");
      applyState();
      object.setAttribute("aria-label", "A pelican pedalling along a seaside path at sunset.");
      scene.classList.add("is-ready");
      poster.setAttribute("aria-hidden", "true");
      button.hidden = false;
    } catch {
      // A still SVG remains visible if the browser cannot expose the animation document.
      scene.classList.remove("is-ready");
      button.hidden = true;
    }
  }

  object.addEventListener("load", initialize);
  if (object.contentDocument && object.contentDocument.documentElement) initialize();
  button.addEventListener("click", () => {
    wantsToPlay = !wantsToPlay;
    manuallyPaused = !wantsToPlay;
    applyState(true);
  });
  preference.addEventListener("change", event => {
    wantsToPlay = !event.matches && !manuallyPaused;
    if (event.matches && svg) svg.classList.remove("motion-allowed");
    applyState();
  });
  document.addEventListener("visibilitychange", () => applyState());
})();

(() => {
  const audio = document.getElementById("background-music");
  const button = document.getElementById("music-toggle");
  const label = document.getElementById("music-button-label");
  const volume = document.getElementById("music-volume");
  const state = document.getElementById("music-state");
  const status = document.getElementById("music-status");
  const dock = document.querySelector(".music-dock");
  audio.volume = Number(volume.value) / 100;
  function reflectPlayback() {
    const playing = !audio.paused;
    dock.classList.toggle("is-playing", playing);
    label.textContent = playing ? "Pause music" : "Play music";
    button.setAttribute("aria-label", label.textContent);
    state.textContent = playing ? "Original funk · playing" : "Original funk · sound off";
  }
  button.addEventListener("click", async () => {
    if (!audio.paused) {
      audio.pause();
      status.textContent = "Music paused.";
      return;
    }
    button.disabled = true;
    try {
      // Playback is requested only by the visitor's click.
      await audio.play();
      status.textContent = "Music playing.";
    } catch {
      state.textContent = "Could not play · try again";
      status.textContent = "Music could not start. Please try again.";
    } finally {
      button.disabled = false;
    }
  });
  volume.addEventListener("input", () => { audio.volume = Number(volume.value) / 100; });
  audio.addEventListener("play", reflectPlayback);
  audio.addEventListener("pause", reflectPlayback);
  audio.addEventListener("error", () => {
    audio.pause();
    button.disabled = false;
    reflectPlayback();
    state.textContent = "Track unavailable";
    status.textContent = "The music file could not be loaded.";
  });
  reflectPlayback();
})();
