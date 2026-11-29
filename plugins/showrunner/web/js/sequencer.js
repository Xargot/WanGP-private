// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Live preview of the edit in the browser: chosen takes back to back with their trims and transitions, the song as the clock,
// and planned shots shown as animatic cards in their slots, so pacing can be judged before (and without) rendering.
import { esc, art } from './ui.js';

const TRACK_LOAD_AHEAD_S = 2;  // a sound track starts loading this long before it plays
const trackKey = track => `${track.path}|${track.start_s}`;

// A shot without a take: its planned length, or less when someone it shows speaks, as it ends after the line (about 0.37 s a word until the line is spoken); as production.py plans it.
function plannedLength(shot, songDriven) {
  const planned = shot.duration_s || 4;
  const lines = songDriven ? [] : (shot.dialogue || []).filter(line => line.line && (shot.cast || []).includes(line.speaker));
  if (!lines.length || (shot.generation?.settings?.audio_guide && !shot.audio_slice)) return planned;  // a shot given audio plays all of it
  const spoken = lines.reduce((total, line) => total + (line.duration_s || 0.37 * (line.line.match(/[\w']+/g) || []).length), 0);
  return Math.min(planned, spoken + 0.3 * (lines.length - 1) + 0.35);
}

export function segments(doc, take) {
  const result = [];
  const songDriven = !!doc.brief.song && doc.edit.audio_mode !== 'clips';  // the song is the clock: transitions keep every shot on its part
  let position = 0;
  for (const shot of doc.shots) {
    if (!shot.included) continue;
    const chosen = take(shot);
    const speed = chosen?.kind === 'image' ? 1 : +(shot.speed || 1);  // the trim is in seconds of the take: its length in the cut follows the speed
    const length = chosen?.duration_s || shot.duration_s || 4;
    const start = +(shot.trim?.[0] || 0);
    const end = shot.trim?.[1] != null ? +shot.trim[1] : Math.min(length, shot.duration_s || length);  // a take ends at the planned length (as in the assembled edit)
    const duration = Math.max(0.1, (chosen ? end - start : plannedLength(shot, songDriven)) / speed);
    let transition = result.length && shot.transition?.type && shot.transition.type !== 'cut' ? { type: shot.transition.type, duration: Math.min(+shot.transition.duration_s || 0.5, duration / 2) } : null;
    if (transition && songDriven) {  // as the assembled edit: the outgoing shot runs into it (its spare frames, then its last frame held)
      transition = { ...transition, duration: Math.min(transition.duration, 1) };
      result.at(-1).duration += transition.duration;
    } else if (transition) position -= transition.duration;  // transitions overlap the two shots, as in the assembled edit
    result.push({ shot, take: chosen, start: position, duration, srcIn: chosen ? start : 0, speed, transition });
    position += duration;
  }
  return result;
}

function cameraTransform(shot, localTime, duration) {
  const cams = shot.camera_track || [];
  const active = cams.find(c => localTime >= (+c.start_s || 0) - 0.02 && localTime <= (+c.end_s || duration) + 0.02) || cams[0];
  const move = `${active?.movement || ''} ${active?.framing || ''} ${shot.camera || ''}`.toLowerCase().replace(/_/g, ' ');
  const segStart = active ? (+active.start_s || 0) : 0;
  const segDur = Math.max(0.1, active ? ((+active.end_s || duration) - segStart) : Math.max(0.1, duration));
  const t = Math.max(0, Math.min(1, (localTime - segStart) / segDur));
  let scale = 1, tx = 0, ty = 0;
  if (/\b(zoom[\s-]?in|push[\s-]?in|dolly[\s-]?in|creep[\s-]?in)\b/.test(move)) scale = 1 + 0.1 * t;
  else if (/\b(zoom[\s-]?out|pull[\s-]?back|pull[\s-]?out|dolly[\s-]?out)\b/.test(move)) scale = 1.1 - 0.1 * t;
  if (/\b(pan[\s-]?left|track[\s-]?left|truck[\s-]?left)\b/.test(move)) { scale = Math.max(scale, 1.08); tx = 3.5 - 7 * t; }
  else if (/\b(pan[\s-]?right|track[\s-]?right|truck[\s-]?right)\b/.test(move)) { scale = Math.max(scale, 1.08); tx = -3.5 + 7 * t; }
  if (/\b(tilt[\s-]?up|crane[\s-]?up|pedestal[\s-]?up)\b/.test(move)) { scale = Math.max(scale, 1.08); ty = 3.5 - 7 * t; }
  else if (/\b(tilt[\s-]?down|crane[\s-]?down|pedestal[\s-]?down)\b/.test(move)) { scale = Math.max(scale, 1.08); ty = -3.5 + 7 * t; }
  if (/\b(handheld|shake|shaky)\b/.test(move)) { scale = Math.max(scale, 1.05); tx += Math.sin(localTime * 9) * 0.9; ty += Math.cos(localTime * 7.3) * 0.7; }
  if (scale === 1 && tx === 0 && ty === 0) return '';
  return `translate(${tx.toFixed(2)}%, ${ty.toFixed(2)}%) scale(${scale.toFixed(4)})`;
}

function blockingCardSvg(shot, environments, cast) {
  const envId = shot.start_state?.environment_id;
  const env = (environments || []).find(e => e.id === envId);
  const cam = (shot.camera_track || [])[0];
  const camText = cam ? `${cam.framing || ''} ${cam.movement || ''}`.trim() : (shot.camera || 'Framing TBD');
  const seenIds = new Set();
  const castNames = [];
  const addSubj = raw => {
    const id = String(raw || '').trim();
    if (!id || seenIds.has(id)) return;
    seenIds.add(id);
    castNames.push((cast || []).find(c => c.id === id)?.name || id);
  };
  (shot.cast || []).forEach(addSubj);
  (shot.actions || []).forEach(a => addSubj(a.subject));
  Object.keys(shot.start_state?.characters || {}).forEach(addSubj);
  const firstAct = (shot.actions || [])[0];
  const rawSummary = (shot.intent || firstAct?.action || shot.generation?.settings?.prompt || '').trim();
  const line1 = rawSummary.slice(0, 68);
  const line2 = rawSummary.length > 68 ? rawSummary.slice(68, 132) + (rawSummary.length > 132 ? '…' : '') : '';
  const figures = castNames.slice(0, 4).map((name, i, arr) => {
    const cx = Math.round(((i + 1) / (arr.length + 1)) * 640);
    return `<g opacity="0.88"><circle cx="${cx}" cy="138" r="20" fill="rgba(255,255,255,0.22)" stroke="rgba(255,255,255,0.65)" stroke-width="2"/><path d="M ${cx - 30} 210 C ${cx - 26} 168, ${cx + 26} 168, ${cx + 30} 210 Z" fill="rgba(255,255,255,0.18)" stroke="rgba(255,255,255,0.6)" stroke-width="2"/><text x="${cx}" y="230" text-anchor="middle" fill="#fff" font-size="13" font-family="system-ui,sans-serif" font-weight="600">${esc(name.slice(0, 16))}</text></g>`;
  }).join('');
  const centerText = `<text x="320" y="164" text-anchor="middle" fill="rgba(255,255,255,0.9)" font-size="15" font-weight="600" font-family="system-ui,sans-serif">${esc(line1 || (shot.title || 'Blocking frame'))}</text>`
    + (line2 ? `<text x="320" y="188" text-anchor="middle" fill="rgba(255,255,255,0.72)" font-size="13" font-family="system-ui,sans-serif">${esc(line2)}</text>` : '');
  const captionAboveHud = figures && line1
    ? `<text x="40" y="264" fill="rgba(255,255,255,0.85)" font-size="12.5" font-family="system-ui,sans-serif">${esc(line1)}</text>`
    : '';
  return `<svg viewBox="0 0 640 360" preserveAspectRatio="xMidYMid meet" style="position:absolute;inset:0;width:100%;height:100%">
    <rect x="24" y="16" width="592" height="328" rx="10" fill="rgba(10,12,18,0.52)" stroke="rgba(255,255,255,0.28)" stroke-dasharray="6 4"/>
    <line x1="221" y1="16" x2="221" y2="344" stroke="rgba(255,255,255,0.09)"/>
    <line x1="419" y1="16" x2="419" y2="344" stroke="rgba(255,255,255,0.09)"/>
    <line x1="24" y1="125" x2="616" y2="125" stroke="rgba(255,255,255,0.09)"/>
    <line x1="24" y1="235" x2="616" y2="235" stroke="rgba(255,255,255,0.09)"/>
    <text x="40" y="44" fill="rgba(255,255,255,0.95)" font-size="16" font-weight="700" font-family="system-ui,sans-serif">${esc((shot.title || shot.id).slice(0, 46))}</text>
    <text x="600" y="44" text-anchor="end" fill="rgba(56,225,208,0.95)" font-size="12" font-family="monospace">${esc(shot.id)} · ${Number(shot.duration_s || 4).toFixed(1)}s</text>
    <text x="40" y="66" fill="rgba(255,255,255,0.72)" font-size="12" font-family="system-ui,sans-serif">${esc(`Camera: ${camText}${env ? ` · Set: ${env.name || env.id}` : ''}`.slice(0, 82))}</text>
    ${figures || centerText}
    ${captionAboveHud}
  </svg>`;
}

export class Sequencer {
  constructor(stage, { songUrl, songOffset = 0, songMode = 'song', fileUrl, onTime, onSegment, animaticOnly = false, showBeatHud = true, environments = [], cast = [] }) {
    this.stage = stage;
    this.fileUrl = fileUrl;
    this.onTime = onTime;
    this.onSegment = onSegment;
    this.songMode = songMode;
    this.songOffset = songOffset;
    this.animaticOnly = !!animaticOnly;
    this.showBeatHud = showBeatHud !== false;
    this.environments = environments || [];
    this.cast = cast || [];
    this.layers = [this.layer(), this.layer()];
    this.hud = document.createElement('div');
    this.hud.className = 'animatic-hud';
    this.hud.style.display = 'none';
    this.stage.append(this.hud);
    this.audio = songUrl ? Object.assign(new Audio(songUrl), { preload: 'auto' }) : null;
    this.time = 0;
    this.playing = false;
    this.segs = [];
    this.tracks = [];
    this.players = new Map();
    this.context = null;
    this.current = -1;
    this.frame = null;
  }

  setContext({ environments, cast, showBeatHud, animaticOnly, render = true } = {}) {
    let visualChanged = false;
    if (environments !== undefined && environments !== this.environments) { this.environments = environments || []; visualChanged = true; }
    if (cast !== undefined && cast !== this.cast) { this.cast = cast || []; visualChanged = true; }
    if (animaticOnly !== undefined && !!animaticOnly !== this.animaticOnly) { this.animaticOnly = !!animaticOnly; visualChanged = true; }
    if (showBeatHud !== undefined) this.showBeatHud = !!showBeatHud;
    if (visualChanged) this.layers.forEach(layer => { layer.segment = -1; });
    if (!render) return;
    if (visualChanged) this.render();
    else {
      const seg = this.segs[this.indexAt(this.time)];
      if (seg) this.updateHud(seg, this.time);
      else if (this.hud) this.hud.style.display = 'none';
    }
  }

  setTracks(tracks) {
    this.tracks = tracks;
    const keys = new Set(tracks.map(trackKey));
    for (const key of [...this.players.keys()]) if (!keys.has(key)) this.dropPlayer(key);
  }

  // A track's player exists around its own time only: a narration can hold dozens of tracks, and a browser opens few connections to a server.
  // Its sound goes through a gain node: the level of a track goes above 0 dB, which an element's volume cannot.
  player(track) {
    const key = trackKey(track);
    if (!this.players.has(key)) {
      this.context ??= new AudioContext();
      const element = Object.assign(new Audio(this.fileUrl(track.path)), { preload: 'auto' });
      const source = this.context.createMediaElementSource(element), gain = this.context.createGain();
      source.connect(gain).connect(this.context.destination);
      this.players.set(key, { element, source, gain });
    }
    return this.players.get(key);
  }

  dropPlayer(key) {
    const { element, source, gain } = this.players.get(key);
    element.pause();
    source.disconnect();
    gain.disconnect();
    element.removeAttribute('src');
    element.load();
    this.players.delete(key);
  }

  // The sound of the assembled edit: the tracks from their start, with their trim, level and fades, and the song at its share of a mix.
  syncSound(time) {
    for (const track of this.tracks) {
      const key = trackKey(track), from = +track.start_s || 0, skip = +track.in_s || 0;
      const known = this.players.get(key);
      const stop = track.out_s != null ? +track.out_s : known && Number.isFinite(known.element.duration) ? known.element.duration : Infinity;
      if (time < from - TRACK_LOAD_AHEAD_S || time >= from + stop - skip) { if (known) this.dropPlayer(key); continue; }
      if (!known && !this.playing) continue;
      const { element, gain } = this.player(track);
      if (!this.playing || time < from) { if (!element.paused) element.pause(); continue; }
      const target = skip + time - from, length = stop - skip;
      if (!element.seeking && Math.abs(element.currentTime - target) > 0.25) { try { element.currentTime = target; } catch { /* not ready */ } }
      if (element.paused) element.play().catch(() => {});
      const fadeIn = +track.fade_in_s || 0, fadeOut = +track.fade_out_s || 0;
      gain.gain.value = 10 ** ((+track.gain_db || 0) / 20) * Math.min(1, fadeIn ? (time - from) / fadeIn : 1, fadeOut ? (length - time + from) / fadeOut : 1);
    }
    if (this.audio) {  // a song the edit cuts short fades out, as in the export
      const fade = this.audio.duration > this.songOffset + this.total + 0.05 ? Math.min(2, this.total / 4) : 0;
      this.audio.volume = (this.songMode === 'mix' ? 0.5 : 1) * (fade ? Math.max(0, Math.min(1, (this.total - time) / fade)) : 1);
    }
  }

  // A take's own sound, as the export plays it: not under a song alone, not when the song already sings it, not when it was detached.
  muted(seg) { return this.songMode === 'song' || seg.shot.sound === false || this.songMode === 'mix' && !!this.audio && !!seg.shot.audio_slice; }

  layer() {
    const element = document.createElement('div');
    element.style.cssText = 'position:absolute;inset:0;opacity:0;transition:none;overflow:hidden';
    element.innerHTML = '<video playsinline preload="auto" style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain"></video>'
      + '<div class="animatic-media" style="position:absolute;inset:0;display:none;will-change:transform">'
      + '<img class="animatic-img" alt="" style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain">'
      + '<img class="animatic-end" alt="" style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain;opacity:0;display:none">'
      + '</div>'
      + '<div class="placeholder-frame" style="display:none;position:absolute;inset:0;overflow:hidden"><div class="ph-art"></div><div class="blocking-svg" style="position:absolute;inset:0"></div></div>';
    this.stage.append(element);
    return {
      element,
      video: element.querySelector('video'),
      mediaWrap: element.querySelector('.animatic-media'),
      image: element.querySelector('.animatic-img'),
      endImage: element.querySelector('.animatic-end'),
      card: element.querySelector('.placeholder-frame'),
      blockingSvg: element.querySelector('.blocking-svg'),
      segment: -1,
      hasEndFade: false,
      animatic: false,
    };
  }

  _previsVisual(shot) {
    const previs = shot.previs || {};
    const startKf = previs.start_keyframe?.path || null;
    const endKf = previs.end_keyframe?.path || null;
    const board = previs.storyboard?.path || null;
    const startPic = Array.isArray(shot.generation?.settings?.image_start) ? shot.generation.settings.image_start[0] : (shot.generation?.settings?.image_start || null);
    const envId = shot.start_state?.environment_id;
    const envRef = envId ? (this.environments.find(e => e.id === envId)?.references?.[0] || null) : null;
    if (startKf) return { primary: startKf, end: endKf, source: endKf ? 'Keyframes' : 'Start keyframe' };
    if (board) return { primary: board, end: null, source: 'Storyboard' };
    if (endKf) return { primary: endKf, end: null, source: 'End keyframe' };
    if (startPic) return { primary: startPic, end: null, source: 'Start picture' };
    if (envRef) return { primary: envRef, end: null, source: 'Environment ref' };
    return { primary: null, end: null, source: 'Blocking card' };
  }

  setSegments(segs) {
    this.segs = segs;
    this.total = segs.length ? Math.max(...segs.map(seg => seg.start + seg.duration)) : 0;
    this.current = -1;
    this.layers.forEach(layer => layer.segment = -1);
    this.seek(Math.min(this.time, this.total));
  }

  indexAt(time) {
    for (let index = this.segs.length - 1; index >= 0; index--) if (time >= this.segs[index].start) return index;
    return 0;
  }

  load(layer, index) {
    if (layer.segment === index) return;
    layer.segment = index;
    const seg = this.segs[index];
    if (!seg) return;
    const kind = this.animaticOnly ? 'planned' : (seg.take?.kind || 'planned');
    layer.hasEndFade = false;
    layer.animatic = kind === 'planned';
    layer.mediaWrap.style.transform = '';
    layer.card.style.transform = '';
    if (kind === 'video') {
      layer.video.style.display = '';
      layer.mediaWrap.style.display = 'none';
      layer.card.style.display = 'none';
      const url = this.fileUrl(seg.take.path);
      if (layer.video.dataset.src !== url) { layer.video.src = url; layer.video.dataset.src = url; }
      layer.video.muted = this.muted(seg) || !this.playing;
      try { layer.video.currentTime = seg.srcIn; } catch { /* metadata not loaded yet */ }
    } else if (kind === 'image') {
      if (!layer.video.paused) layer.video.pause();
      layer.video.style.display = 'none';
      layer.mediaWrap.style.display = '';
      layer.card.style.display = 'none';
      layer.image.src = this.fileUrl(seg.take.path);
      layer.endImage.style.display = 'none';
    } else {
      if (!layer.video.paused) layer.video.pause();
      layer.video.style.display = 'none';
      const vis = this._previsVisual(seg.shot);
      if (vis.primary) {
        layer.mediaWrap.style.display = '';
        layer.card.style.display = 'none';
        layer.image.src = this.fileUrl(vis.primary);
        if (vis.end) {
          layer.endImage.src = this.fileUrl(vis.end);
          layer.endImage.style.display = '';
          layer.endImage.style.opacity = '0';
          layer.hasEndFade = true;
        } else {
          layer.endImage.style.display = 'none';
        }
      } else {
        layer.mediaWrap.style.display = 'none';
        layer.card.style.display = '';
        layer.card.querySelector('.ph-art').setAttribute('style', art(seg.shot.id + seg.shot.section, seg.shot.intent));
        layer.blockingSvg.innerHTML = blockingCardSvg(seg.shot, this.environments, this.cast);
      }
    }
  }

  updateHud(seg, time) {
    if (!this.hud) return;
    const shot = seg.shot;
    const hasTracks = (shot.actions?.length || shot.camera_track?.length || shot.expression_track?.length || shot.audio_track?.length);
    if (!this.showBeatHud || (!this.animaticOnly && !hasTracks)) {
      this.hud.style.display = 'none';
      return;
    }
    const local = Math.max(0, time - seg.start);
    const inWin = b => local >= (+b.start_s || 0) - 0.02 && local <= (+b.end_s || seg.duration) + 0.02;
    const acts = (shot.actions || []).filter(inWin).map(a => `${a.subject ? `${a.subject}: ` : ''}${a.action || ''}${a.target_pose ? ` → ${a.target_pose}` : ''}`).filter(Boolean);
    const cams = (shot.camera_track || []).filter(inWin).map(c => `${c.framing || ''} ${c.movement || ''}`.trim()).filter(Boolean);
    const exprs = (shot.expression_track || []).filter(inWin).map(e => `${e.subject ? `${e.subject}: ` : ''}${e.expression || ''}`).filter(Boolean);
    const auds = (shot.audio_track || []).filter(inWin).map(a => `[${a.kind || 'audio'}] ${a.text || ''}`.trim()).filter(Boolean);
    const vis = this._previsVisual(shot);
    this.hud.style.display = '';
    this.hud.innerHTML = `<div class="ah-top"><span><b>${esc(shot.title || shot.id)}</b> <span class="mono">${local.toFixed(1)}s / ${seg.duration.toFixed(1)}s</span></span><span class="ah-src">${esc(this.animaticOnly || !seg.take ? vis.source : 'Take')}</span></div>`
      + (cams.length ? `<div class="ah-row ah-cam"><span>CAM</span>${esc(cams.join(' · '))}</div>` : '')
      + (acts.length ? `<div class="ah-row ah-act"><span>ACT</span>${esc(acts.join(' · '))}</div>` : '')
      + (exprs.length ? `<div class="ah-row ah-exp"><span>EXP</span>${esc(exprs.join(' · '))}</div>` : '')
      + (auds.length ? `<div class="ah-row ah-aud"><span>AUD</span>${esc(auds.join(' · '))}</div>` : '');
  }

  render() {
    const time = this.time;
    this.syncSound(time);
    const index = this.indexAt(time);
    const seg = this.segs[index];
    if (!seg) {
      this.layers.forEach(layer => {
        layer.element.style.opacity = '0';
        if (!layer.video.paused) layer.video.pause();
      });
      if (this.hud) this.hud.style.display = 'none';
      this.current = -1;
      return;
    }
    const next = this.segs[index + 1];
    const [front, back] = this.layers[0].segment === index ? this.layers : this.layers[1].segment === index ? [this.layers[1], this.layers[0]] : this.layers;
    this.load(front, index);
    front.element.style.opacity = '1';
    front.element.style.zIndex = '1';
    let backOpacity = 0;
    if (next) {
      this.load(back, index + 1);
      const into = time - next.start;
      if (next.transition && into > -0.001) {
        const progress = Math.min(1, into / next.transition.duration);
        backOpacity = progress;
        if (next.transition.type !== 'crossfade') {
          const color = next.transition.type === 'fade_white' ? '#fff' : '#000';
          this.stage.style.background = color;
          front.element.style.opacity = String(Math.max(0, 1 - progress * 2));
          backOpacity = Math.max(0, progress * 2 - 1);
        }
        if (back.video.style.display !== 'none' && this.playing && back.video.paused) back.video.play().catch(() => {});
      }
    }
    back.element.style.opacity = String(backOpacity);
    back.element.style.zIndex = '2';
    this.sync(front, seg, time);
    if (next && backOpacity > 0) this.sync(back, next, time);
    this.updateHud(seg, time);
    if (index !== this.current) {
      this.current = index;
      this.onSegment?.(seg, index);
    }
  }

  sync(layer, seg, time) {
    if (layer.video.style.display === 'none') {
      if (layer.animatic) {
        const local = Math.max(0, time - seg.start);
        const tf = cameraTransform(seg.shot, local, seg.duration);
        if (layer.mediaWrap.style.display !== 'none') layer.mediaWrap.style.transform = tf;
        else layer.card.style.transform = tf;
        if (layer.hasEndFade) {
          const prog = Math.max(0, Math.min(1, local / Math.max(0.1, seg.duration)));
          // Hold start keyframe for first 25%, smoothly crossfade to end keyframe over middle 50%, hold end for final 25%
          const fade = Math.max(0, Math.min(1, (prog - 0.25) / 0.5));
          layer.endImage.style.opacity = fade.toFixed(3);
        }
      }
      return;
    }
    const target = seg.srcIn + Math.max(0, time - seg.start) * seg.speed;
    if (!this.playing) {
      if (Math.abs(layer.video.currentTime - target) > 0.04) { try { layer.video.currentTime = target; } catch { /* not ready */ } }
      if (!layer.video.paused) layer.video.pause();
      return;
    }
    layer.video.muted = this.muted(seg);
    if (layer.video.playbackRate !== seg.speed) layer.video.playbackRate = seg.speed;
    if (layer.video.paused) layer.video.play().catch(() => {});
    if (Math.abs(layer.video.currentTime - target) > 0.25) { try { layer.video.currentTime = target; } catch { /* not ready */ } }
  }

  seek(time) {
    this.time = Math.max(0, Math.min(time, this.total || 0));
    if (this.audio) { try { this.audio.currentTime = this.songOffset + this.time; } catch { /* not ready */ } }
    this.stage.style.background = '#000';
    this.render();
    this.onTime?.(this.time);
  }

  play() {
    if (!this.segs.length) return;
    if (this.time >= this.total - 0.05) this.seek(0);
    this.playing = true;
    if (this.tracks.length) { this.context ??= new AudioContext(); this.context.resume().catch(() => {}); }  // made on the user's press: browsers allow sound from there
    if (this.audio && this.songMode !== 'clips') { this.audio.currentTime = this.songOffset + this.time; this.audio.play().catch(() => {}); }
    this.last = performance.now();
    const tick = now => {
      if (!this.playing) return;
      if (this.audio && this.songMode !== 'clips' && !this.audio.paused) this.time = this.audio.currentTime - this.songOffset;
      else this.time += (now - this.last) / 1000;
      this.last = now;
      if (this.time >= this.total) { this.pause(); this.seek(this.total); return; }
      this.stage.style.background = '#000';
      this.render();
      this.onTime?.(this.time);
      this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }

  pause() {
    this.playing = false;
    cancelAnimationFrame(this.frame);
    this.audio?.pause();
    this.layers.forEach(layer => layer.video.pause());
    this.players.forEach(player => player.element.pause());
  }

  toggle() { this.playing ? this.pause() : this.play(); return this.playing; }

  destroy() {
    this.pause();
    this.layers.forEach(layer => { layer.video.removeAttribute('src'); layer.video.load(); layer.element.remove(); });
    this.hud?.remove();
    if (this.audio) { this.audio.removeAttribute('src'); this.audio.load(); }
    [...this.players.keys()].forEach(key => this.dropPlayer(key));
    this.context?.close();
  }
}
