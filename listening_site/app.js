"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const clips = window.LISTENING_CATALOG?.clips;
  const status = text => {
    $("status").textContent = text;
    $("status").hidden = !text;
  };
  if (!clips?.length) {
    status("The listening catalog is missing. Restore media/catalog.js and reload the page.");
    $("play").disabled = true;
    return;
  }

  const order = clips[0].variants.map(v => v.id);
  const fromDisk = location.protocol === "file:";
  const localFiles = new Map();
  const fadeSeconds = 0.006;
  let bank;
  let context;
  let selected = order[0];
  let requested = false;
  let voices = [];
  let offset = 0;
  let startedAt = 0;
  let changedAt = 0;
  let timer;
  let scrubbing = false;

  function audioContext() {
    if (!context) {
      const Audio = window.AudioContext || window.webkitAudioContext;
      context = new Audio({ latencyHint: "interactive" });
    }
    return context;
  }

  function time(t) {
    const seconds = Math.floor(t);
    return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
  }

  function position() {
    return voices.length
      ? (offset + Math.max(0, context.currentTime - startedAt)) % bank.clip.duration
      : offset;
  }

  function drawTime() {
    const t = scrubbing ? $("seek").valueAsNumber : position();
    if (!scrubbing) $("seek").value = t;
    $("clock").textContent = time(t) + " / " + time(bank.clip.duration);
  }

  function gainFor(variant) {
    if (variant.id !== selected) return 0;
    return $("match").checked ? 10 ** ((bank.clip.matchLufs - variant.lufs) / 20) : 1;
  }

  function switchGains() {
    if (!voices.length) return;
    const now = context.currentTime;
    const progress = Math.min(1, (now - changedAt) / fadeSeconds);
    for (const voice of voices) {
      // A second key can arrive before the previous fade has finished.
      const level = voice.from + (voice.to - voice.from) * progress;
      voice.from = level;
      voice.to = gainFor(voice.variant);
      const gain = voice.node.gain;
      gain.cancelScheduledValues(now);
      gain.setValueAtTime(level, now);
      gain.linearRampToValueAtTime(voice.to, now + fadeSeconds);
    }
    changedAt = now;
  }

  function stopVoices() {
    offset = position();
    for (const { source, node } of voices) {
      source.stop();
      source.disconnect();
      node.disconnect();
    }
    voices = [];
    clearInterval(timer);
  }

  function startIfReady() {
    if (!requested || voices.length || !bank.buffers || context.state !== "running") return;
    voices = bank.variants.map((variant, i) => {
      const source = context.createBufferSource();
      source.buffer = bank.buffers[i];
      source.loop = true;
      source.loopEnd = bank.clip.duration;
      const node = context.createGain();
      const level = gainFor(variant);
      node.gain.value = level;
      source.connect(node).connect(context.destination);
      return { source, node, variant, from: level, to: level };
    });
    if (offset >= bank.clip.duration) offset = 0;
    changedAt = context.currentTime;
    startedAt = changedAt + 0.015;
    for (const { source } of voices) source.start(startedAt, offset);
    timer = setInterval(drawTime, 100);
    drawTime();
  }

  function setRequested(value) {
    requested = value;
    $("play").textContent = value ? "Pause" : "Play";
  }

  function requestPlay() {
    setRequested(true);
    if (fromDisk && !localFiles.size) {
      $("folder").click();
      return;
    }
    if (bank.failed) selectSong(bank.clip);
    try {
      const ctx = audioContext();
      if (ctx.state === "running") startIfReady();
      else ctx.resume().then(startIfReady).catch(() => {
        setRequested(false);
        status("Audio could not start. Press Play to try again.");
      });
    } catch {
      setRequested(false);
      status("This browser could not start Web Audio.");
    }
  }

  function togglePlay() {
    if (!requested) return requestPlay();
    setRequested(false);
    stopVoices();
    drawTime();
  }

  function chooseVersion(index) {
    const id = order[index];
    if (!bank.variants.some(v => v.id === id)) return;
    if (selected !== id) {
      selected = id;
      switchGains();
      for (const button of $("versions").children) {
        button.setAttribute("aria-pressed", String(button.dataset.id === id));
      }
    }
    if (!requested || context?.state !== "running") requestPlay();
  }

  async function load(song) {
    try {
      const ctx = audioContext();
      const signal = song.controller.signal;
      let complete = 0;
      status("Loading 0 / " + song.variants.length);
      const buffers = await Promise.all(song.variants.map(async variant => {
        let bytes;
        if (fromDisk) {
          const file = localFiles.get(variant.src.slice("media/".length));
          if (!file) throw Error("The selected folder is missing " + variant.src);
          bytes = await file.arrayBuffer();
        } else {
          const response = await fetch(variant.src, { signal });
          if (!response.ok) throw Error("Could not read " + variant.src);
          bytes = await response.arrayBuffer();
        }
        if (signal.aborted) throw Error("Song changed");
        const buffer = await ctx.decodeAudioData(bytes);
        if (Math.abs(buffer.duration - song.clip.duration) > 1.5 / buffer.sampleRate) {
          throw Error(variant.label + " has a different duration from the reference.");
        }
        if (!signal.aborted) status("Loading " + (++complete) + " / " + song.variants.length);
        return buffer;
      }));
      if (bank !== song) return;
      song.buffers = buffers;
      status("");
      startIfReady();
    } catch (error) {
      if (bank !== song) return;
      song.controller.abort();
      song.failed = true;
      setRequested(false);
      status("Could not load audio. Press Play to retry. " + error.message);
    }
  }

  function element(tag, text, className) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function downloads(cell, variant, clip) {
    const files = [["FLAC", variant.src]];
    if (variant.bitstream) files.push(["M4A", variant.bitstream]);
    if (variant.id === "hybrid") files.push(["SHC", "media/" + clip.id + "/hybrid.shc"]);
    for (const [format, url] of files) {
      const link = element("a", format);
      link.href = url;
      link.download = clip.id + "-" + variant.id + "." + format.toLowerCase();
      cell.append(" ", link);
    }
  }

  function renderSong() {
    const { clip, variants } = bank;
    $("versions").replaceChildren();
    $("metrics").replaceChildren();
    for (const variant of variants) {
      const index = order.indexOf(variant.id);
      const key = String(index + 1);
      const rate = variant.kbps == null ? "" : Number(variant.kbps.toFixed(2)).toString();
      const button = element("button", "", "version");
      button.type = "button";
      button.dataset.id = variant.id;
      button.setAttribute("aria-keyshortcuts", key);
      button.setAttribute("aria-pressed", String(variant.id === selected));
      button.append(element("kbd", key), element("span", variant.label), element("span", rate, "rate"));
      button.onclick = () => chooseVersion(index);
      $("versions").append(button);

      const row = $("metrics").insertRow();
      row.insertCell().textContent = variant.label;
      const delta = variant.deltaKbps;
      row.insertCell().textContent = delta == null ? "—" : (delta > 0 ? "+" : "") + delta.toFixed(4);
      row.insertCell().textContent = variant.siSdr?.toFixed(2) ?? "—";
      row.insertCell().textContent = variant.lufs.toFixed(2);
      downloads(row.insertCell(), variant, clip);
    }
    $("route").textContent = "Encoding path for Ours — " + clip.route.map(r =>
      r.start.toFixed(2) + " s " + (r.mode === "singing" ? "vocals" : "instrumental")).join(" → ");
    $("seek").max = clip.duration;
    drawTime();
  }

  function selectSong(clip) {
    if (bank) {
      bank.controller.abort();
      stopVoices();
    }
    offset = 0;
    scrubbing = false;
    const variants = order.map(id => clip.variants.find(v => v.id === id)).filter(Boolean);
    bank = { clip, variants, controller: new AbortController(), buffers: null, failed: false };
    if (!variants.some(v => v.id === selected)) selected = variants[0].id;
    renderSong();
    if (fromDisk && !localFiles.size) status("Select the local media folder to load the tracks.");
    else load(bank);
  }

  for (const clip of clips) $("song").add(new Option(clip.title + " · " + clip.artist, clip.id));
  $("song").onchange = () => {
    selectSong(clips.find(c => c.id === $("song").value));
    $("play").focus();
  };
  $("local").hidden = !fromDisk;
  $("folder").onchange = () => {
    localFiles.clear();
    for (const file of $("folder").files) {
      localFiles.set(file.webkitRelativePath.split("/").slice(-2).join("/"), file);
    }
    selectSong(bank.clip);
    if (requested) requestPlay();
  };
  $("folder").oncancel = () => { if (!localFiles.size) setRequested(false); };
  $("play").onclick = togglePlay;
  $("match").onchange = switchGains;
  $("seek").oninput = () => { scrubbing = true; drawTime(); };
  $("seek").onchange = () => {
    const t = $("seek").valueAsNumber;
    stopVoices();
    offset = t;
    scrubbing = false;
    startIfReady();
    drawTime();
  };
  $("seek").onpointercancel = () => { scrubbing = false; drawTime(); };
  document.addEventListener("keydown", event => {
    if (event.isComposing || event.altKey || event.ctrlKey || event.metaKey) return;
    if (/^[1-9]$/.test(event.key) && Number(event.key) <= order.length) {
      event.preventDefault();
      if (!event.repeat) chooseVersion(Number(event.key) - 1);
    } else if (event.key === " " && !event.target.closest("select,summary,input[type=checkbox],input[type=file]")) {
      event.preventDefault();
      if (!event.repeat) togglePlay();
    }
  });
  selectSong(clips[0]);
})();
